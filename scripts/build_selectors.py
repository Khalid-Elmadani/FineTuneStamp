"""Stable selectors built directly from the RELEASED OpenStamp selector A_rel (no k-means, no P).

Every new selector has the form A_new = A_rel M (M: 4096 x 4096), the least-squares solution of
  (1/N) sum_clean ||A h - A_rel h||^2  +  w * E_aug ||A h_aug - A_rel h_0||^2
i.e. "keep the released scores on clean hidden states" plus "give the same scores when h_0 is
perturbed". The perturbation h_aug defines the family (d = h_ft - h_0 from the released run):
  pair   h_aug = h_0 + sqrt(s) d           real (h_0, h_ft) pairs:  A_new h_ft ~ A_rel h_0
  drift  h_aug = h_0 + e, E[ee'] = s E[dd'] noise shaped like the drift, independent of h_0
  noise  h_aug = h_0 + e, e ~ N(0, s sig2 I) isotropic noise of the same total size as the drift
Closed form: A_new (S_h + w S_aug) = A_rel (S_h + w S_tgt), with S_h = clean second moment,
S_aug = E[h_aug h_aug'], S_tgt = E[h_0 h_aug']. w = 0 gives A_rel exactly (checked).
Optionally (--match_scale) each A_new is multiplied by one scalar so that its mean top-1 score on
clean validation states equals A_rel's (shrinkage would otherwise weaken the watermark).

Data: clean h_0 = the 1.5M M_0 hidden states of the OpenStamp repo's
scripts/generate_hidden_states.py; pairs = h_ft from the released model's own
fine-tuning run (collect_hidden_pairs.py). 20% of the pair prefixes are held out (fixed seed); the last --n_val clean rows are held out for fidelity.

Metrics per selector:
  fid_top1    top-1 green list of A_new h_0 == that of A_rel h_0 (clean val rows)
  fid_cos     cos(A_new h_0, A_rel h_0) (clean val rows)
  agree@s     top-1 of A_new h_ft == top-1 of A_new h_0 (held-out pairs, checkpoint s)
  margin, top1_value, lists_used, entropy_bits on clean val rows (strength / diversity proxies)
Picks one setting per family: highest agree@<pick_step> with fid_top1 >= --min_fidelity, copied to
<out_dir>/selectors/<family>_pick.pth (every swept selector is saved as <family>_w<w>_s<s>.pth).
"""

import argparse
import csv
import itertools
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finetunestamp.paths import BASELINE_SELECTOR, WORK  # noqa: E402
from finetunestamp.wm_utils import load_selector  # noqa: E402

R = str(WORK)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--released_selector", default=BASELINE_SELECTOR,
                   help='A_base: a .pth path, or "baseline" = downloaded from the released checkpoint.')
    p.add_argument("--h0", default=f"{R}/prefixes/openwebtext_Llama-2-7b-hf/hidden_states.pt")
    p.add_argument("--num_samples", type=int, default=1_500_000)
    p.add_argument("--n_val", type=int, default=100_000, help="Last rows of h0 held out for fidelity metrics.")
    p.add_argument("--pairs_dir", default=f"{R}/pairs/owt_ft")
    p.add_argument("--train_steps", default="250,1000,2500")
    p.add_argument("--eval_steps", default="250,1000,2500")
    p.add_argument("--heldout_frac", type=float, default=0.2)
    p.add_argument("--families", default="pair,drift,noise")
    p.add_argument("--weights", default="0.03,0.1,0.3,1,3")
    p.add_argument("--scales", default="1,4")
    p.add_argument("--match_scale", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--min_fidelity", type=float, default=0.9)
    p.add_argument("--pick_step", type=int, default=2500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cache_dir", default=f"{R}/cache")
    p.add_argument("--out_dir", default=f"{R}/sweep")
    p.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    return p.parse_args()


def gram(A, B=None, chunk=100_000):
    """A^T B in float64, chunked."""
    B = A if B is None else B
    out = torch.zeros(A.shape[1], B.shape[1], dtype=torch.float64)
    for i in range(0, A.shape[0], chunk):
        out.addmm_(A[i:i + chunk].double().T, B[i:i + chunk].double())
    return out


@torch.no_grad()
def scores(A, H, chunk=100_000):
    Af = A.float()
    return torch.cat([H[i:i + chunk].float() @ Af.T for i in range(0, H.shape[0], chunk)])


@torch.no_grad()
def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out = Path(args.out_dir); (out / "selectors").mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    print("config:", json.dumps(vars(args), indent=2), flush=True)
    t0 = time.time()

    A_rel = load_selector(args.released_selector)  # (L, D) bf16
    A_rel64 = A_rel.double()
    H = torch.load(args.h0, mmap=True)[:args.num_samples]
    N, D = H.shape

    # ---- held-out split of the pair prefixes (fixed seed) ----
    meta = json.load(open(Path(args.pairs_dir) / "meta.json"))
    n_pairs = int(meta["num_rows"])
    rng = np.random.default_rng(args.seed)
    order = torch.from_numpy(rng.permutation(n_pairs))
    n_ho = int(args.heldout_frac * n_pairs)
    ho_rows, tr_rows = order[:n_ho].sort().values, order[n_ho:].sort().values

    # ---- clean second moment S_h over rows [0, N - n_val) minus held-out pair rows ----
    n_base_end = N - args.n_val
    cache = cache_dir / f"clean_gram_n{n_base_end}_ho{n_ho}_seed{args.seed}.pt"
    if cache.exists():
        S_h = torch.load(cache)
        print(f"loaded {cache}", flush=True)
    else:
        S_h = gram(H[:n_base_end])
        S_h -= gram(H[ho_rows])  # exclude held-out pair prefixes from the fit
        S_h /= (n_base_end - n_ho)
        torch.save(S_h, cache)
    print(f"clean gram done ({time.time() - t0:.0f}s)", flush=True)

    # ---- pair statistics (training pair prefixes, stacked over checkpoints) ----
    steps_tr = [int(s) for s in args.train_steps.split(",")]
    steps_ev = [int(s) for s in args.eval_steps.split(",")]
    h0p = H[:n_pairs].clone()
    hft = {s: torch.load(Path(args.pairs_dir) / f"h_ft_step{s}.pt") for s in sorted(set(steps_tr + steps_ev))}
    H0 = torch.cat([h0p[tr_rows]] * len(steps_tr))
    Dd = torch.cat([hft[s][tr_rows].float() - h0p[tr_rows].float() for s in steps_tr])
    n_aug = H0.shape[0]
    G0 = gram(H0) / n_aug           # E[h0 h0']
    C = gram(H0, Dd) / n_aug        # E[h0 d']
    Mdd = gram(Dd) / n_aug          # E[d d']
    sig2 = float(torch.trace(Mdd)) / D
    drift_stats = {"n_aug_rows": n_aug, "mean_drift_norm": float(Dd.norm(dim=1).mean()),
                   "mean_h0_norm": float(H0.float().norm(dim=1).mean()), "iso_sigma": sig2 ** 0.5}
    print("drift stats:", json.dumps(drift_stats), f"({time.time() - t0:.0f}s)", flush=True)
    del H0, Dd

    def aug_terms(fam, s):
        """(S_aug, S_tgt): E[h_aug h_aug'] and E[h_0 h_aug']."""
        r = s ** 0.5
        if fam == "pair":
            return G0 + r * (C + C.T) + s * Mdd, G0 + r * C
        if fam == "drift":
            return G0 + s * Mdd, G0
        if fam == "noise":
            return G0 + s * sig2 * torch.eye(D, dtype=torch.float64), G0
        raise ValueError(fam)

    eps = 1e-8 * float(torch.trace(S_h)) / D

    def solve(S_aug=None, S_tgt=None, w=0.0):
        lhs, rhs = S_h.clone(), S_h.clone()
        if w > 0:
            lhs += w * S_aug; rhs += w * S_tgt
        lhs.diagonal().add_(eps)
        # A lhs = A_rel rhs  ->  lhs A' = (A_rel rhs)'   (lhs symmetric)
        return torch.linalg.solve(lhs, (A_rel64 @ rhs).T).T

    # ---- evaluation data ----
    X_val = H[n_base_end:N].clone()
    h0_ho = h0p[ho_rows]
    s_rel_val = scores(A_rel, X_val)
    top_rel_val = s_rel_val.argmax(1)
    top1_rel_mean = float(s_rel_val.max(1).values.mean())

    def evaluate(A):
        r = {}
        sv = scores(A, X_val)
        r["fid_top1"] = float((sv.argmax(1) == top_rel_val).float().mean())
        r["fid_cos"] = float(F.cosine_similarity(sv, s_rel_val, dim=1).mean())
        t2 = sv.topk(2, dim=1).values
        r["margin"] = float((t2[:, 0] - t2[:, 1]).mean())
        r["top1_value"] = float(t2[:, 0].mean())
        counts = torch.bincount(sv.argmax(1), minlength=A.shape[0]).double()
        pr = counts[counts > 0] / counts.sum()
        r["lists_used"] = int((counts > 0).sum())
        r["entropy_bits"] = float(-(pr * pr.log2()).sum())
        s0 = scores(A, h0_ho)
        top0 = s0.argmax(1)
        for st in steps_ev:
            sf = scores(A, hft[st][ho_rows])
            r[f"agree@{st}"] = float((sf.argmax(1) == top0).float().mean())
            r[f"cos@{st}"] = float(F.cosine_similarity(sf, s0, dim=1).mean())
        return r

    def finalize(A64):
        scale = 1.0
        if args.match_scale:
            scale = top1_rel_mean / float(scores(A64, X_val).max(1).values.mean())
        return (A64 * scale).to(A_rel.dtype), scale

    # sanity: w = 0 reproduces A_rel. Checked on the SCORES on clean val states: the tiny eps ridge
    # only changes A in directions where clean h has ~no variance (weight error ~1e-4, below the
    # bf16 resolution of A_rel), which do not affect the scores.
    A0 = solve()
    w0_err = float((A0 - A_rel64).abs().max() / A_rel64.abs().max())
    s0_val = scores(A0, X_val)
    w0_score_err = float((s0_val - s_rel_val).norm() / s_rel_val.norm())
    w0_top1 = float((s0_val.argmax(1) == top_rel_val).float().mean())
    print(f"w=0 vs A_rel: weight rel max err {w0_err:.2e} | score rel err {w0_score_err:.2e} | "
          f"top-1 agreement {w0_top1:.5f}", flush=True)
    assert w0_score_err < 1e-3 and w0_top1 > 0.999, "closed form does not reproduce A_rel at w=0"
    del s0_val

    rows = []
    res = {"family": "released", "w": 0.0, "s": 0.0, "scale": 1.0, **evaluate(A_rel)}
    rows.append(res); print("released", json.dumps(res), flush=True)
    for fam, w, s in itertools.product(args.families.split(","), [float(x) for x in args.weights.split(",")],
                                       [float(x) for x in args.scales.split(",")]):
        S_aug, S_tgt = aug_terms(fam, s)
        A, scale = finalize(solve(S_aug, S_tgt, w))
        name = f"{fam}_w{w:g}_s{s:g}"
        torch.save(A, out / "selectors" / f"{name}.pth")
        res = {"family": fam, "w": w, "s": s, "scale": scale, **evaluate(A)}
        rows.append(res)
        print(name, json.dumps(res), flush=True)

    # ---- pick one setting per family ----
    key = f"agree@{args.pick_step}"
    picks = {}
    for fam in args.families.split(","):
        ok = [r for r in rows if r["family"] == fam and r["fid_top1"] >= args.min_fidelity]
        if not ok:
            print(f"[pick] {fam}: no setting with fid_top1 >= {args.min_fidelity}", flush=True)
            continue
        best = max(ok, key=lambda r: r[key])
        name = f"{fam}_w{best['w']:g}_s{best['s']:g}"
        shutil.copy(out / "selectors" / f"{name}.pth", out / "selectors" / f"{fam}_pick.pth")
        picks[fam] = {"from": name, **best}
        print(f"[pick] {fam}_pick = {name}: {key} {best[key]:.3f}, fid_top1 {best['fid_top1']:.3f}", flush=True)

    with open(out / "sweep.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    json.dump({"config": vars(args), "drift_stats": drift_stats, "w0_rel_err": w0_err, "w0_score_err": w0_score_err, "w0_top1": w0_top1, "picks": picks,
               "runtime_sec": time.time() - t0, "results": rows}, open(out / "sweep.json", "w"), indent=2)

    keys = ["fid_top1", "fid_cos", "margin", "lists_used", "scale"] + [f"agree@{s}" for s in steps_ev]
    print("\n" + f"{'selector':<24}" + "".join(f"{k[:10]:>11}" for k in keys))
    for r in rows:
        nm = "released" if r["family"] == "released" else f"{r['family']}_w{r['w']:g}_s{r['s']:g}"
        print(f"{nm:<24}" + "".join(f"{r[k]:>11.3f}" if isinstance(r[k], float) else f"{r[k]:>11}" for k in keys))
    print("picks:", {k: v["from"] for k, v in picks.items()})
    print("saved to", out)


if __name__ == "__main__":
    main()
