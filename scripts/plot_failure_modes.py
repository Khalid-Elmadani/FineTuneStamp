"""Compare detectability and selector drift across LoRA adapter parts (all / internal / lm_head),
plus the oracle-selector experiment and its sampler control when present.

Reads <eval_root>/<run>{,_internal,_lm_head}/step_*.json written by eval_detection.py
and saves failure_modes.png + failure_modes.csv in <eval_root>/<run>_failure_modes/.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finetunestamp.paths import WORK  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval_root", default=f"{WORK}/eval")
    p.add_argument("--run", default="owt_baseline_c4")
    return p.parse_args()


def load(d):
    rs = sorted((json.load(open(p)) for p in Path(d).glob("step_*.json")), key=lambda r: r["step"])
    return rs


def main():
    args = parse_args()
    root = Path(args.eval_root)
    parts = {"all": root / args.run, "internal": root / f"{args.run}_internal", "lm_head": root / f"{args.run}_lm_head",
             "ft_control": root / f"{args.run}_ft", "oracle": root / f"{args.run}_oracle"}
    data = {k: load(v) for k, v in parts.items() if v.exists()}
    out = root / f"{args.run}_failure_modes"
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "failure_modes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["adapter_part", "step", "tpr_at_1pct_fpr", "auroc", "pos_mean",
                    "selector_cosine", "selector_top1_agreement"])
        for k, rs in data.items():
            for r in rs:
                d = r.get("selector_drift", {})
                m = r["metrics_vs_human"]
                w.writerow([k, r["step"], m["tpr_at_1pct_fpr"], m["auroc"], m["pos_mean"],
                            d.get("selector_cosine", ""), d.get("selector_top1_agreement", "")])
    print(open(out / "failure_modes.csv").read())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = {"all": "full LoRA (real FT)", "internal": "attn/MLP only (hidden-state drift)",
              "lm_head": "lm_head only (unembedding drift)",
              "ft_control": "full LoRA, custom sampler (control)",
              "oracle": "full LoRA + oracle selector (h_0)"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for k, rs in data.items():
        xs = [r["step"] for r in rs]
        axes[0].plot(xs, [r["metrics_vs_human"]["tpr_at_1pct_fpr"] for r in rs], "o-", label=labels[k])
        axes[1].plot(xs, [r["metrics_vs_human"]["pos_mean"] for r in rs], "o-", label=labels[k])
        dr = [(r["step"], r["selector_drift"]["selector_top1_agreement"]) for r in rs if "selector_drift" in r]
        if dr:
            axes[2].plot(*zip(*dr), "o-", label=labels[k])
    neg = json.load(open(parts["all"] / "negatives.json"))["human"] if (parts["all"] / "negatives.json").exists() else None
    if neg:
        axes[1].axhline(sum(neg) / len(neg), color="gray", ls=":", label="human text mean")
    axes[0].set(title="TPR@1%FPR", xlabel="LoRA steps", ylim=(0, 1.02))
    axes[1].set(title="mean LLR score of generations", xlabel="LoRA steps")
    axes[2].set(title="selector top-1 agreement with M_0", xlabel="LoRA steps", ylim=(0, 1.02))
    for ax in axes:
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=8); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "failure_modes.png", dpi=150)
    print("saved to", out)


if __name__ == "__main__":
    main()
