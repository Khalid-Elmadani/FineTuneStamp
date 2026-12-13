"""Oracle-selector experiment: how much detectability would a perfectly stable selector keep?

Generation uses the fine-tuned model, but the watermark offset is computed from M_0's hidden
states instead of the fine-tuned ones:

    logits_t = (W_ft - dW) h_ft + dW h_0 ,        dW = G (S P)

W_ft is the fine-tuned lm_head (M_w's U + dW + any lm_head LoRA update), h_ft / h_0 are the
last hidden states of the fine-tuned model / M_0 on the same prefix. Everything the fine-tuning
changed is kept, except the green-list *selection*, which is frozen to M_0's. That is the ideal
a fine-tuning-stable selector aims for.

  --mode oracle : the formula above
  --mode ft     : control; plain sampling from the fine-tuned model with the same loop
                  (should reproduce eval_detection.py, e.g. TPR about 0.67 at step 2500)

Sampling matches eval_detection.py: temperature 1, top_k=0, top_p=1, exactly max_tokens new
tokens (EOS suppressed, like min_new_tokens). Detection uses the same fixed detector (M_0 + key)
and human negatives. Results: <output_dir>/step_<s>.json (resumable), summary.csv.
"""

import argparse
import csv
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
from finetunestamp import wm_utils  # noqa: E402
from finetunestamp.wm_utils import (build_detector, detection_metrics, get_device, load_finetuned,  # noqa: E402
                          load_lm, load_prompts, load_tokenizer, score_texts)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base_model", default="meta-llama/Llama-2-7b-hf")
    p.add_argument("--wm_model", default="openstamp/llama2-7b-openstamp-L254-delta1.0-gamma0.25")
    p.add_argument("--selector", default=None,
                   help="Selector .pth or 'baseline' (released, downloaded). Selector .pth the run in --ft_dir started from (M_0 + G A built in memory, released "
                        "key); also used by the detector. Default: the released checkpoint --wm_model.")
    p.add_argument("--ft_dir", default=f"{WORK}/ft/owt_baseline")
    p.add_argument("--mode", default="oracle", choices=["oracle", "ft"])
    p.add_argument("--adapter_part", default="all", choices=["all", "internal", "lm_head"])
    p.add_argument("--steps", default="0,250,500,1000,1500,2000,2500")
    p.add_argument("--prompts_file", default=f"{WORK}/data/c4_realnewslike_val_prompts.jsonl")
    p.add_argument("--num_samples", type=int, default=500)
    p.add_argument("--gen_batch_size", type=int, default=64)
    p.add_argument("--score_batch_size", type=int, default=16)
    p.add_argument("--max_tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--negatives_from", default=f"{WORK}/eval/owt_baseline_c4",
                   help="Directory with negatives.json from eval_detection.py (recomputed if missing).")
    p.add_argument("--output_dir", default=None,
                   help="Default: $FINETUNESTAMP_WORK/eval/<run>_<mode>[_<adapter_part>]")
    return p.parse_args()


@torch.no_grad()
def sample(ft, base, wm_G, selector, tok, prompts, args, device, oracle):
    """Batched ancestral sampling with KV caches. If oracle, add dW h_0 (h_0 from M_0) to the
    logits of `ft`, whose lm_head must already have dW removed."""
    eos = tok.eos_token_id
    G = wm_G.to(device=device, dtype=torch.float32)        # (V, L)
    sel = selector.to(device=device, dtype=torch.float32)  # (L, d)
    tok.padding_side = "left"
    outs = []
    try:
        for i in range(0, len(prompts), args.gen_batch_size):
            enc = tok(prompts[i:i + args.gen_batch_size], return_tensors="pt", padding=True).to(device)
            ids, attn = enc.input_ids, enc.attention_mask
            pos = (attn.cumsum(-1) - 1).clamp(min=0)
            cache_ft = cache_0 = None
            step_ids, step_pos = ids, pos
            new = []
            for t in range(args.max_tokens):
                o_ft = ft(input_ids=step_ids, attention_mask=attn, position_ids=step_pos,
                          past_key_values=cache_ft, use_cache=True)
                cache_ft = o_ft.past_key_values
                logits = o_ft.logits[:, -1].float()
                if oracle:
                    o_0 = base.model(input_ids=step_ids, attention_mask=attn, position_ids=step_pos,
                                     past_key_values=cache_0, use_cache=True)
                    cache_0 = o_0.past_key_values
                    h0 = o_0.last_hidden_state[:, -1].float()           # (B, d)
                    logits = logits + (h0 @ sel.T) @ G.T                # + dW h_0
                logits[:, eos] = -float("inf")                          # fixed length
                probs = torch.softmax(logits / args.temperature, dim=-1)
                nxt = torch.multinomial(probs, 1)                       # (B, 1)
                new.append(nxt)
                step_ids = nxt
                step_pos = step_pos[:, -1:] + 1
                attn = torch.cat([attn, torch.ones_like(nxt)], dim=1)
            gen = torch.cat(new, dim=1)
            outs.extend(tok.batch_decode(gen, skip_special_tokens=True))
            del cache_ft, cache_0
            print(f"  generated {len(outs)}/{len(prompts)}", flush=True)
    finally:
        tok.padding_side = "right"
    return outs


def main():
    args = parse_args()
    from transformers import set_seed
    device = get_device()
    run = Path(args.ft_dir).name
    suffix = f"_{args.mode}" + ("" if args.adapter_part == "all" else f"_{args.adapter_part}")
    out = Path(args.output_dir or f"{WORK}/eval/{run}{suffix}")
    out.mkdir(parents=True, exist_ok=True)
    print("config:", json.dumps(vars(args), indent=2))
    print(f"torch {torch.__version__} | device {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""), flush=True)
    json.dump(vars(args), open(out / "eval_config.json", "w"), indent=2)
    torch.manual_seed(args.seed)

    steps = [int(s) for s in args.steps.split(",")]
    tok = load_tokenizer(args.base_model)
    rows = load_prompts(args.prompts_file, args.num_samples)
    prompts = [r["prompt_text"] for r in rows]

    base = load_lm(args.base_model, device)
    if args.selector:
        detector = wm_utils.build_openstamp(base, tok, wm_utils.load_selector(args.selector),
                                            **wm_utils.WM_KEY)
    else:
        detector, _ = build_detector(base, tok, args.wm_model)
    G, selector = detector.watermarking_matrix, detector.final_weight
    dW = (G.float() @ selector.float())  # (V, d), CPU float32

    neg_src = Path(args.negatives_from) / "negatives.json"
    if neg_src.exists():
        neg = json.load(open(neg_src))["human"]
    else:
        neg = score_texts(detector, [r["human_text"] for r in rows], args.score_batch_size).tolist()
    print(f"negatives: n={len(neg)} mean {np.mean(neg):.3f}", flush=True)

    for step in steps:
        step_path = out / f"step_{step}.json"
        if step_path.exists():
            print(f"[step {step}] already done, skipping")
            continue
        t0 = time.time()
        print(f"[step {step}] mode={args.mode} adapter_part={args.adapter_part}", flush=True)
        ft = load_finetuned(args.wm_model, args.ft_dir, step, device, args.adapter_part, args.selector)
        if args.mode == "oracle":
            with torch.no_grad():  # remove the watermark offset from the fine-tuned lm_head
                w = ft.lm_head.weight
                w.copy_((w.float() - dW.to(w.device)).to(w.dtype))
        set_seed(args.seed)
        texts = sample(ft, base, G, selector, tok, prompts, args, device, oracle=args.mode == "oracle")
        del ft
        gc.collect()
        torch.cuda.empty_cache()
        scores = score_texts(detector, texts, args.score_batch_size)
        res = {"step": step, "mode": args.mode, "adapter_part": args.adapter_part,
               "metrics_vs_human": detection_metrics(scores, neg), "runtime_sec": time.time() - t0}
        print(f"[step {step}]", json.dumps(res["metrics_vs_human"]), flush=True)
        res["scores"] = scores.tolist()
        res["texts"] = texts
        json.dump(res, open(step_path, "w"))

    done = sorted((json.load(open(p)) for p in out.glob("step_*.json")), key=lambda r: r["step"])
    keys = ["auroc", "tpr_at_1pct_fpr", "tpr_at_0.1pct_fpr", "pos_mean", "neg_mean"]
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step"] + keys)
        for r in done:
            w.writerow([r["step"]] + [r["metrics_vs_human"][k] for k in keys])
    print(f"\nmode={args.mode} adapter_part={args.adapter_part}\nstep | " + " | ".join(keys))
    for r in done:
        print(f"{r['step']:>5} | " + " | ".join(f"{r['metrics_vs_human'][k]:.3f}" for k in keys))
    print("saved to", out)


if __name__ == "__main__":
    main()
