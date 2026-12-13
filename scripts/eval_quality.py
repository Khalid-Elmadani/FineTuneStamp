"""Watermark strength and text quality of different selectors BEFORE fine-tuning (Table 2 of the paper).

Each selector A = S P (L x d) is turned into a watermark with the same key
(seed, gamma, delta): M_w = M_0 with lm_head U + G A. For each selector we report:
  - detection: TPR@1%FPR / AUROC on --num_samples C4 RealNewsLike continuations
    (negatives = human continuations, scored by that selector's detector)
  - quality:   perplexity of the generations under an oracle LM (default Llama-2-13B)
  - clustering: number of green lists used and assignment entropy on held-out M_0 hidden
    states, plus adjusted mutual information / Rand index of each selector's top-1 green list
    vs the first selector (k-means numbers its clusters arbitrarily, so we compare partitions,
    not matrices)
M_0's own generations are also scored for a perplexity reference.

Usage:
  python scripts/eval_quality.py \
      --selector baseline=baseline \
      --selector pair_w3_s4=work/sweep/selectors/pair_w3_s4.pth
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from finetunestamp.paths import BASELINE_SELECTOR, OPENSTAMP_REPO, WORK  # noqa: E402,F401
from finetunestamp.wm_utils import (load_selector, build_openstamp, detection_metrics, generate, get_device,  # noqa: E402
                          load_lm, load_prompts, load_tokenizer, oracle_ppl, score_texts)



def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selector", action="append", default=None,
                   help="NAME=PATH to a selector_matrix.pth (repeatable). The first one is the reference "
                        "for clustering agreement. Default: only the released selector.")
    p.add_argument("--base_model", default="meta-llama/Llama-2-7b-hf")
    p.add_argument("--oracle_model", default="meta-llama/Llama-2-13b-hf")
    p.add_argument("--delta", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=0.25)
    p.add_argument("--wm_seed", type=int, default=15485863)
    p.add_argument("--prompts_file", default=f"{WORK}/data/c4_realnewslike_val_prompts.jsonl")
    p.add_argument("--num_samples", type=int, default=500)
    p.add_argument("--gen_batch_size", type=int, default=64)
    p.add_argument("--score_batch_size", type=int, default=16)
    p.add_argument("--max_tokens", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output_dir", default=f"{WORK}/quality")
    return p.parse_args()


@torch.no_grad()
def m0_hidden_states(base, tok, texts, device, batch_size=16):
    """M_0 last hidden states at the positions the detector scores (skip BOS, right padding)."""
    tok.padding_side = "right"
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True).to(device)
        h = base.model(**enc).last_hidden_state[:, 1:-1].float()
        mask = enc.attention_mask[:, 2:].bool()
        out.append(h[mask].cpu())
    return torch.cat(out)


def clustering_stats(labels, k):
    counts = np.bincount(labels, minlength=k)
    p = counts[counts > 0] / counts.sum()
    return {"lists_used": int((counts > 0).sum()), "k": int(k),
            "assignment_entropy_bits": float(-(p * np.log2(p)).sum()),
            "max_entropy_bits": float(np.log2(k)),
            "largest_list_share": float(counts.max() / counts.sum())}


def main():
    args = parse_args()
    from transformers import set_seed
    from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

    device = get_device()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sel_specs = args.selector or ["baseline=baseline"]
    selectors = {}
    for spec in sel_specs:
        name, path = spec.split("=", 1)
        selectors[name] = load_selector(path)
    print("config:", json.dumps(vars(args), indent=2))
    print("selectors:", {k: tuple(v.shape) for k, v in selectors.items()}, flush=True)
    json.dump(vars(args), open(out / "eval_config.json", "w"), indent=2)
    t0 = time.time()

    tok = load_tokenizer(args.base_model)
    rows = load_prompts(args.prompts_file, args.num_samples)
    prompts = [r["prompt_text"] for r in rows]
    human = [r["human_text"] for r in rows]

    base = load_lm(args.base_model, device)  # M_0, never modified (detector + hidden states)
    gen = load_lm(args.base_model, device)   # copy whose lm_head is swapped per selector
    U = gen.lm_head.weight.detach().clone()

    # Held-out M_0 hidden states (on human text) for clustering comparisons
    H = m0_hidden_states(base, tok, human, device, args.score_batch_size)
    print(f"held-out hidden states: {tuple(H.shape)}", flush=True)

    results, texts = {}, {}
    labels_ref = None
    for name, A in selectors.items():
        print(f"=== selector {name} ===", flush=True)
        det = build_openstamp(base, tok, A, args.delta, args.gamma, args.wm_seed)
        with torch.no_grad():
            gen.lm_head.weight.copy_(det.augmented_unembedding)
        set_seed(args.seed)
        wm_text = generate(gen, tok, prompts, device, args.gen_batch_size, args.max_tokens)
        s_wm = score_texts(det, wm_text, args.score_batch_size)
        s_h = score_texts(det, human, args.score_batch_size)
        r = {"detection": detection_metrics(s_wm, s_h)}

        labels = (H @ A.float().T).argmax(1).numpy()
        r["clustering"] = clustering_stats(labels, A.shape[0])
        if labels_ref is None:
            labels_ref = labels
        else:
            r["clustering"]["ami_vs_first"] = float(adjusted_mutual_info_score(labels_ref, labels))
            r["clustering"]["ari_vs_first"] = float(adjusted_rand_score(labels_ref, labels))
        r["selector_row_norm_mean"] = float(A.float().norm(dim=1).mean())
        results[name], texts[name] = r, wm_text
        print(name, json.dumps(r), flush=True)
        del det
        gc.collect()
        torch.cuda.empty_cache()

    with torch.no_grad():
        gen.lm_head.weight.copy_(U)
    set_seed(args.seed)
    texts["M_0 (no watermark)"] = generate(gen, tok, prompts, device, args.gen_batch_size, args.max_tokens)
    texts["human"] = human
    del gen, base, U
    gc.collect()
    torch.cuda.empty_cache()

    print(f"loading oracle {args.oracle_model} for perplexity", flush=True)
    oracle = load_lm(args.oracle_model, device)
    for name, ts in texts.items():
        ppl = oracle_ppl(oracle, tok, prompts, ts, device, args.score_batch_size)
        results.setdefault(name, {})["ppl"] = {"mean": float(np.mean(ppl)), "median": float(np.median(ppl))}
        print(f"ppl {name}: mean {np.mean(ppl):.2f} median {np.median(ppl):.2f}", flush=True)
    results["runtime_sec"] = time.time() - t0

    json.dump(results, open(out / "selector_comparison.json", "w"), indent=2)
    json.dump({k: v[:20] for k, v in texts.items()}, open(out / "sample_texts.json", "w"), indent=2)

    print("\n" + "=" * 70)
    print(f"{'name':<22} {'TPR@1%':>7} {'AUROC':>7} {'PPL':>7} {'lists':>6} {'AMI':>6}")
    for name in texts:
        r = results[name]
        d, c = r.get("detection", {}), r.get("clustering", {})
        print(f"{name:<22} {d.get('tpr_at_1pct_fpr', float('nan')):>7.3f} {d.get('auroc', float('nan')):>7.3f} "
              f"{r['ppl']['mean']:>7.2f} {c.get('lists_used', 0):>6} {c.get('ami_vs_first', float('nan')):>6.3f}")
    print("saved to", out)


if __name__ == "__main__":
    main()
