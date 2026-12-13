"""Collect every result of the paper into one JSON file and print the paper's tables.

Reads (all optional; missing parts are skipped):
  $FINETUNESTAMP_WORK/eval/<run>/summary.csv          detection over fine-tuning steps (eval_detection.py,
                                                       eval_oracle_selector.py)
  $FINETUNESTAMP_WORK/sweep/sweep.json                 selector sweep (build_selectors.py)
  $FINETUNESTAMP_WORK/pairs/owt_ft/meta.json           hidden-state drift (collect_hidden_pairs.py)
  $FINETUNESTAMP_WORK/quality/selector_comparison.json quality before fine-tuning (eval_quality.py)
  $FINETUNESTAMP_WORK/paraphrase/paraphrase_results.json  paraphrase robustness (eval_paraphrase.py)

Run names follow the README: <data>_<selector>_<prompts>[_<part>], e.g. owt_baseline_c4,
owm_pair_w3_s4_math, code_baseline_code_oracle.

  python scripts/collect_results.py          # -> $FINETUNESTAMP_WORK/results.json
"""

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from finetunestamp.paths import WORK  # noqa: E402

SELECTORS = ["baseline", "pair_w3_s4", "pair_w0.3_s4", "drift_w0.3_s4", "noise_w0.1_s4"]
SETTINGS = [("owt", "c4", "OWT (same docs)"), ("owtdisj", "c4", "OWT (new docs)"),
            ("owm", "c4", "Math -> C4"), ("owm", "math", "Math -> math"),
            ("code", "c4", "Code -> C4"), ("code", "code", "Code -> code")]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", default=str(WORK))
    p.add_argument("--late_from", type=int, default=1500, help="'Late' mean over steps >= this.")
    p.add_argument("--out", default=None, help="Default: <work>/results.json")
    return p.parse_args()


def read_summary(path):
    rows = list(csv.DictReader(open(path)))
    run = {"step": [int(r["step"]) for r in rows], "tpr": [float(r["tpr_at_1pct_fpr"]) for r in rows]}
    if rows and "selector_top1_agreement" in rows[0]:
        run["agree"] = [float(r["selector_top1_agreement"]) if r["selector_top1_agreement"] else None
                        for r in rows]
    return run


def load_json(path):
    return json.load(open(path)) if Path(path).exists() else None


def main():
    args = parse_args()
    W = Path(args.work)
    res = {"runs": {}}
    for f in sorted((W / "eval").glob("*/summary.csv")):
        res["runs"][f.parent.name] = read_summary(f)
    for key, path in (("sweep", W / "sweep" / "sweep.json"), ("drift", W / "pairs" / "owt_ft" / "meta.json"),
                      ("quality", W / "quality" / "selector_comparison.json"),
                      ("paraphrase", W / "paraphrase" / "paraphrase_results.json")):
        d = load_json(path)
        if d is not None:
            res[key] = d
    out = Path(args.out or W / "results.json")
    json.dump(res, open(out, "w"), indent=1)
    print(f"collected {len(res['runs'])} runs + {[k for k in res if k != 'runs']} -> {out}\n")

    R = res["runs"]

    def late(name):
        r = R.get(name)
        if r is None:
            return None
        v = [t for s, t in zip(r["step"], r["tpr"]) if s >= args.late_from]
        return sum(v) / len(v) if v else None

    def at(name, step):
        r = R.get(name)
        return r["tpr"][r["step"].index(step)] if r and step in r["step"] else None

    fmt = lambda v: f"{v:6.3f}" if v is not None else "     -"  # noqa: E731
    print(f"TPR@1%FPR, mean over steps >= {args.late_from} (step 2500 in brackets)")
    print(f"{'setting':<18}" + "".join(f"{s:>22}" for s in SELECTORS))
    for data, prompts, label in SETTINGS:
        cells = [f"{fmt(late(f'{data}_{k}_{prompts}'))} [{fmt(at(f'{data}_{k}_{prompts}', 2500))}]"
                 for k in SELECTORS]
        print(f"{label:<18}" + "".join(f"{c:>22}" for c in cells))

    print("\nFailure modes, TPR@1%FPR at step 2500")
    for run in ("owt_baseline_c4", "owm_baseline_math", "owm_pair_w3_s4_math", "code_baseline_code",
                "code_pair_w3_s4_code"):
        print(f"  {run:<24}" + "".join(f"{p or 'full'}={fmt(at(run + ('_' + p if p else ''), 2500))}  "
                                       for p in ("", "internal", "lm_head", "oracle")))

    if "drift" in res:
        print("\nHidden-state drift of the baseline run (pairs/owt_ft/meta.json)")
        for s, v in res["drift"]["steps"].items():
            m = v.get("vs_stored_h0", {})
            print(f"  step {s:>5}: rel. change {m.get('rel_diff', float('nan')):.3f}, "
                  f"cos {m.get('cos_mean', float('nan')):.3f}")
    if "sweep" in res:
        print("\nSelector sweep (fidelity / held-out agreement @2500); picks:",
              {k: v["from"] for k, v in res["sweep"].get("picks", {}).items()})
        for r in res["sweep"]["results"]:
            print(f"  {r['family']:<9} w={r['w']:<5g} s={r['s']:<3g} fid {r['fid_top1']:.3f}  "
                  f"agree {r['agree@2500']:.3f}")
    if "quality" in res:
        print("\nBefore fine-tuning (C4 prompts): TPR@1%FPR, LLR gap, PPL (Llama-2-13B), AMI vs first selector")
        for k, v in res["quality"].items():
            if isinstance(v, dict) and "detection" in v:
                det = v["detection"]
                print(f"  {k:<16} TPR {det['tpr_at_1pct_fpr']:.3f}  gap {det['pos_mean'] - det['neg_mean']:.3f}  "
                      f"PPL {v['ppl']['mean']:.2f}  AMI {v['clustering'].get('ami_vs_first', float('nan')):.2f}")
            elif isinstance(v, dict) and "ppl" in v:
                print(f"  {k:<16} PPL {v['ppl']['mean']:.2f}")
    if "paraphrase" in res:
        print("\nParaphrase robustness, TPR@1%FPR (generated -> paraphrased)")
        for k, v in res["paraphrase"].items():
            if isinstance(v, dict) and "generated" in v:
                print(f"  {k:<16} {v['generated']['tpr_at_1pct_fpr']:.3f} -> "
                      f"{v['paraphrased']['tpr_at_1pct_fpr']:.3f}")


if __name__ == "__main__":
    main()
