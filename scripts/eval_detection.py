"""Detectability of OpenStamp after LoRA fine-tuning, as a curve over training steps.

For each step s in --steps (0 = the released M_w, without fine-tuning):
  load M_w, merge the LoRA adapter at <ft_dir>/checkpoint-s, generate continuations of the
  C4 RealNewsLike prompts, and score them with the fixed detector (M_0 + key).
  The detector never sees the fine-tuned model, as in our threat model.
Negatives are the human continuations of the same prompts (as in OpenStamp). Optionally,
--base_negatives adds M_0 generations as a second negative set.

Each step's results go to <output_dir>/step_<s>.json, and steps already done are skipped,
so a re-submitted job resumes. At the end: summary.csv and tpr_vs_steps.png.

Failure-mode analysis (--adapter_part):
  all       apply the full LoRA update (the real fine-tuned model)
  internal  apply only the attn/MLP adapters -> hidden-state drift alone (lm_head = M_w's)
  lm_head   apply only the lm_head adapter   -> unembedding drift alone (hidden states = M_w's)
Dropped adapters are disabled by zeroing their LoRA B matrices before merging.
--selector_drift also compares the selector activations s = (S P) h on the generated texts,
with h from the evaluated model vs from M_0 (cosine similarity and top-1 green-list agreement).
"""

import argparse
import csv
import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from finetunestamp.paths import BASELINE_SELECTOR, OPENSTAMP_REPO, WORK  # noqa: E402,F401
from finetunestamp import wm_utils  # noqa: E402
from finetunestamp.wm_utils import (build_detector, detection_metrics, generate, get_device,  # noqa: E402
                          load_lm, load_prompts, load_tokenizer, score_texts)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base_model", default="meta-llama/Llama-2-7b-hf")
    p.add_argument("--wm_model", default="openstamp/llama2-7b-openstamp-L254-delta1.0-gamma0.25")
    p.add_argument("--selector", default=None,
                   help="Selector .pth or 'baseline' (released, downloaded). Selector .pth: M_w = M_0 + G A built in memory (released key), and the detector uses "
                        "this selector. Must be the selector the run in --ft_dir was fine-tuned from.")
    p.add_argument("--ft_dir", default=f"{WORK}/ft/owt_baseline",
                   help="Directory containing checkpoint-<step>/ LoRA adapters.")
    p.add_argument("--steps", default="all",
                   help="Comma-separated steps (0 = no fine-tuning), or 'all' = 0 plus every checkpoint found.")
    p.add_argument("--prompts_file", default=f"{WORK}/data/c4_realnewslike_val_prompts.jsonl")
    p.add_argument("--num_samples", type=int, default=500)
    p.add_argument("--gen_batch_size", type=int, default=64)
    p.add_argument("--score_batch_size", type=int, default=16)
    p.add_argument("--max_tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--base_negatives", action="store_true", help="Also use M_0 generations as negatives.")
    p.add_argument("--negatives_from", default=None,
                   help="Reuse negatives.json from this directory (e.g. the 'all' run) instead of recomputing.")
    p.add_argument("--adapter_part", default="all", choices=["all", "internal", "lm_head"],
                   help="Which LoRA adapters to apply (failure-mode analysis).")
    p.add_argument("--selector_drift", action="store_true",
                   help="Also measure selector drift (S P h_model vs S P h_M0) on the generated texts.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output_dir", default=None,
                   help="Default: $FINETUNESTAMP_WORK/eval/<basename of ft_dir>[_<adapter_part>]")
    return p.parse_args()


def resolve_steps(args):
    found = sorted(int(m.group(1)) for d in Path(args.ft_dir).glob("checkpoint-*")
                   if (m := re.fullmatch(r"checkpoint-(\d+)", d.name)))
    if args.steps == "all":
        return [0] + found
    steps = [int(s) for s in args.steps.split(",")]
    missing = [s for s in steps if s > 0 and s not in found]
    if missing:
        raise FileNotFoundError(f"no checkpoint for steps {missing} in {args.ft_dir} (found {found})")
    return steps


def load_finetuned(args, step, device):
    return wm_utils.load_finetuned(args.wm_model, args.ft_dir, step, device, args.adapter_part, args.selector)


@torch.no_grad()
def selector_drift(model, base, selector, tok, texts, device, batch_size=16):
    """Compare selector activations s = (S P) h from `model` vs M_0 (`base`) on the same texts.
    Uses the same positions the detector scores (skip BOS, right padding)."""
    sel = selector.to(device=device, dtype=torch.float32)  # (L, d)
    tok.padding_side = "right"
    cos_sum, agree_sum, n_tok = 0.0, 0.0, 0
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True).to(device)
        h_m = model.model(**enc).last_hidden_state.float()[:, 1:-1]
        h_0 = base.model(**enc).last_hidden_state.float()[:, 1:-1]
        mask = enc.attention_mask[:, 2:].bool()
        s_m, s_0 = h_m @ sel.T, h_0 @ sel.T  # (B, T, L)
        cos = torch.nn.functional.cosine_similarity(s_m, s_0, dim=-1)
        agree = (s_m.argmax(-1) == s_0.argmax(-1)).float()
        cos_sum += cos[mask].sum().item()
        agree_sum += agree[mask].sum().item()
        n_tok += mask.sum().item()
    return {"selector_cosine": cos_sum / n_tok, "selector_top1_agreement": agree_sum / n_tok, "n_tokens": n_tok}


def main():
    args = parse_args()
    from transformers import set_seed
    device = get_device()
    suffix = "" if args.adapter_part == "all" else f"_{args.adapter_part}"
    out = Path(args.output_dir or f"{WORK}/eval/{Path(args.ft_dir).name}{suffix}")
    out.mkdir(parents=True, exist_ok=True)
    print("config:", json.dumps(vars(args), indent=2))
    print(f"torch {torch.__version__} | device {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""), flush=True)
    json.dump(vars(args), open(out / "eval_config.json", "w"), indent=2)

    steps = resolve_steps(args)
    print("steps to evaluate:", steps, flush=True)

    tok = load_tokenizer(args.base_model)
    rows = load_prompts(args.prompts_file, args.num_samples)
    prompts = [r["prompt_text"] for r in rows]
    human = [r["human_text"] for r in rows]

    # Detector (fixed for the whole run) and negative scores, computed once and cached
    base = load_lm(args.base_model, device)
    if args.selector:
        detector = wm_utils.build_openstamp(base, tok, wm_utils.load_selector(args.selector),
                                            **wm_utils.WM_KEY)
    else:
        detector, wm_cfg = build_detector(base, tok, args.wm_model)
    neg_path = out / "negatives.json"
    if not neg_path.exists() and args.negatives_from:
        src = Path(args.negatives_from) / "negatives.json"
        if src.exists():
            print(f"reusing negatives from {src}")
            neg_path.write_text(src.read_text())
    if neg_path.exists():
        neg = json.load(open(neg_path))
    else:
        neg = {"human": score_texts(detector, human, args.score_batch_size).tolist()}
        if args.base_negatives:
            set_seed(args.seed)
            base_text = generate(base, tok, prompts, device, args.gen_batch_size, args.max_tokens, args.temperature)
            neg["base_model"] = score_texts(detector, base_text, args.score_batch_size).tolist()
            neg["base_model_text"] = base_text
        json.dump(neg, open(neg_path, "w"))
    print("negatives:", {k: f"mean {np.mean(v):.3f}" for k, v in neg.items() if not k.endswith("_text")}, flush=True)

    for step in steps:
        step_path = out / f"step_{step}.json"
        if step_path.exists():
            res = json.load(open(step_path))
            if args.selector_drift and "selector_drift" not in res:
                # Done earlier without drift: add it using the saved texts (no regeneration)
                print(f"[step {step}] adding selector drift to existing results", flush=True)
                model = load_finetuned(args, step, device)
                res["selector_drift"] = selector_drift(model, base, detector.final_weight, tok, res["texts"],
                                                       device, args.score_batch_size)
                print(f"[step {step}] drift", json.dumps(res["selector_drift"]), flush=True)
                json.dump(res, open(step_path, "w"))
                del model
                gc.collect()
                torch.cuda.empty_cache()
            else:
                print(f"[step {step}] already done, skipping")
            continue
        t0 = time.time()
        print(f"[step {step}] loading fine-tuned model", flush=True)
        model = load_finetuned(args, step, device)
        set_seed(args.seed)  # same sampling seed at every step
        texts = generate(model, tok, prompts, device, args.gen_batch_size, args.max_tokens, args.temperature)
        drift = None
        if args.selector_drift:
            drift = selector_drift(model, base, detector.final_weight, tok, texts, device, args.score_batch_size)
            print(f"[step {step}] drift", json.dumps(drift), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        scores = score_texts(detector, texts, args.score_batch_size)
        res = {"step": step, "adapter_part": args.adapter_part,
               "metrics_vs_human": detection_metrics(scores, neg["human"])}
        if drift is not None:
            res["selector_drift"] = drift
        if "base_model" in neg:
            res["metrics_vs_base_model"] = detection_metrics(scores, neg["base_model"])
        res["runtime_sec"] = time.time() - t0
        print(f"[step {step}]", json.dumps(res["metrics_vs_human"]), flush=True)
        res["scores"] = scores.tolist()
        res["texts"] = texts
        json.dump(res, open(step_path, "w"))

    # summary (all completed steps, including ones from earlier runs)
    done = sorted((json.load(open(p)) for p in out.glob("step_*.json")), key=lambda r: r["step"])
    keys = ["auroc", "tpr_at_1pct_fpr", "tpr_at_0.1pct_fpr", "pos_mean", "neg_mean"]
    dkeys = ["selector_cosine", "selector_top1_agreement"]

    def row(r):
        d = r.get("selector_drift", {})
        return [r["metrics_vs_human"][k] for k in keys] + [d.get(k, float("nan")) for k in dkeys]

    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step"] + keys + dkeys)
        for r in done:
            w.writerow([r["step"]] + row(r))
    print(f"\nadapter_part={args.adapter_part}\nstep | " + " | ".join(keys + dkeys))
    for r in done:
        print(f"{r['step']:>5} | " + " | ".join(f"{v:.3f}" for v in row(r)))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.5))
    xs = [r["step"] for r in done]
    ax.plot(xs, [r["metrics_vs_human"]["tpr_at_1pct_fpr"] for r in done], "o-", label="TPR@1%FPR")
    ax.plot(xs, [r["metrics_vs_human"]["auroc"] for r in done], "s--", label="AUROC")
    ax.set_xlabel("LoRA fine-tuning steps"); ax.set_ylim(0, 1.02); ax.grid(alpha=.3); ax.legend()
    ax.set_title(f"OpenStamp Llama-2-7B, LoRA adapters: {args.adapter_part}")
    fig.tight_layout(); fig.savefig(out / "tpr_vs_steps.png", dpi=150)
    print("saved to", out)


if __name__ == "__main__":
    main()
