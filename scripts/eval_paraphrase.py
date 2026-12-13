"""Paraphrase robustness of OpenStamp watermarks built from different selectors (OpenStamp paper setup).

For each selector A (same key: delta 1.0, gamma 0.25, seed 15485863), M_w = M_0 with lm_head U + G A:
  1. gen:   500 continuations of the C4 RealNewsLike prompts (200 new tokens, temperature 1,
            top_k 0, top_p 1, seed 42), as in all our evals.
  2. para:  paraphrase each completion with the OpenStamp repo's own paraphraser
            (scripts/paraphrase_llm.py: Qwen2.5-14B-Instruct, its instruction/chat template, prompt +
            completion given, num_beams=3 as run_config.py passes, batch 8, max_new_tokens =
            longest completion + 50, torch seed 42).
  3. score: the selector's LLR detector (M_0 + key) on the watermarked texts and on their
            paraphrases; negatives = the (unparaphrased) human continuations, as in the repo.
Stages are cached per selector in <output_dir>/<name>/{gen,para}.json, so the job resumes.
Output: <output_dir>/paraphrase_results.json and a table in the log.

Usage:
  python scripts/eval_paraphrase.py --selector baseline=PATH --selector pair_w3_s4=PATH ...
"""

import argparse
import gc
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from finetunestamp.paths import BASELINE_SELECTOR, OPENSTAMP_REPO, WORK  # noqa: E402,F401
from finetunestamp.wm_utils import (load_selector, WM_KEY, apply_selector_watermark, build_openstamp, detection_metrics,  # noqa: E402
                          generate, get_device, load_lm, load_prompts, load_tokenizer, score_texts)

REPO = OPENSTAMP_REPO


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selector", action="append", required=True, help="NAME=PATH (repeatable)")
    p.add_argument("--base_model", default="meta-llama/Llama-2-7b-hf")
    p.add_argument("--prompts_file", default=f"{WORK}/data/c4_realnewslike_val_prompts.jsonl")
    p.add_argument("--num_samples", type=int, default=500)
    p.add_argument("--gen_batch_size", type=int, default=64)
    p.add_argument("--score_batch_size", type=int, default=16)
    p.add_argument("--max_tokens", type=int, default=200)
    p.add_argument("--para_batch_size", type=int, default=8)
    p.add_argument("--para_num_beams", type=int, default=3)
    p.add_argument("--para_temperature", type=float, default=0.7)
    p.add_argument("--para_top_p", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output_dir", default=f"{WORK}/paraphrase")
    return p.parse_args()


def load_repo_paraphraser():
    """Import the OpenStamp repo's scripts/paraphrase_llm.py by path (our own `scripts` package would
    shadow the repo's)."""
    spec = importlib.util.spec_from_file_location("openstamp_paraphrase_llm", REPO / "scripts" / "paraphrase_llm.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def free():
    gc.collect()
    torch.cuda.empty_cache()


def main():
    args = parse_args()
    from transformers import set_seed
    device = get_device()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    sels = dict(s.split("=", 1) for s in args.selector)
    print("config:", json.dumps(vars(args), indent=2), flush=True)
    json.dump(vars(args), open(out / "config.json", "w"), indent=2)
    t0 = time.time()

    tok = load_tokenizer(args.base_model)
    rows = load_prompts(args.prompts_file, args.num_samples)
    prompts = [r["prompt_text"] for r in rows]
    human = [r["human_text"] for r in rows]

    # ---- 1. generation (one in-memory watermark per selector) ----
    todo = [n for n in sels if not (out / n / "gen.json").exists()]
    if todo:
        gen = load_lm(args.base_model, device)
        U = gen.lm_head.weight.detach().clone()
        for name in todo:
            print(f"[gen] {name}", flush=True)
            with torch.no_grad():
                gen.lm_head.weight.copy_(U)
            apply_selector_watermark(gen, tok, sels[name])
            set_seed(args.seed)
            texts = generate(gen, tok, prompts, device, args.gen_batch_size, args.max_tokens)
            (out / name).mkdir(exist_ok=True)
            json.dump({"prompts": prompts, "texts": texts}, open(out / name / "gen.json", "w"))
        del gen, U
        free()
    print(f"generation done ({time.time() - t0:.0f}s)", flush=True)

    # ---- 2. paraphrasing with the repo's paraphraser ----
    todo = [n for n in sels if not (out / n / "para.json").exists()]
    if todo:
        pl = load_repo_paraphraser()
        print(f"[para] instruction: {pl.INSTRUCTION}", flush=True)
        paraphraser = pl.LlamaParaphraser(model_name="Qwen/Qwen2.5-14B-Instruct")
        for name in todo:
            print(f"[para] {name}", flush=True)
            texts = json.load(open(out / name / "gen.json"))["texts"]
            torch.manual_seed(args.seed)
            para = pl.run_paraphrasing(paraphraser, "hf", prompts, texts, max_new_tokens=256,
                                       temperature=args.para_temperature, top_p=args.para_top_p,
                                       num_beams=args.para_num_beams, batch_size=args.para_batch_size)
            json.dump({"paraphrases": para}, open(out / name / "para.json", "w"))
        del paraphraser
        free()
    print(f"paraphrasing done ({time.time() - t0:.0f}s)", flush=True)

    # ---- 3. detection ----
    base = load_lm(args.base_model, device)
    results = {}
    for name, path in sels.items():
        det = build_openstamp(base, tok, load_selector(path), **WM_KEY)
        texts = json.load(open(out / name / "gen.json"))["texts"]
        para = json.load(open(out / name / "para.json"))["paraphrases"]
        s_h = score_texts(det, human, args.score_batch_size)
        s_g = score_texts(det, texts, args.score_batch_size)
        s_p = score_texts(det, para, args.score_batch_size)
        n_words_g = float(np.mean([len(t.split()) for t in texts]))
        n_words_p = float(np.mean([len(t.split()) for t in para]))
        results[name] = {"generated": detection_metrics(s_g, s_h), "paraphrased": detection_metrics(s_p, s_h),
                         "mean_words": {"generated": n_words_g, "paraphrased": n_words_p}}
        json.dump({"human": s_h.tolist(), "generated": s_g.tolist(), "paraphrased": s_p.tolist()},
                  open(out / name / "scores.json", "w"))
        print(name, json.dumps(results[name]), flush=True)
        del det
        free()
    results["runtime_sec"] = time.time() - t0
    json.dump(results, open(out / "paraphrase_results.json", "w"), indent=2)

    print("\n" + "=" * 92)
    print(f"{'selector':<22}{'TPR@1% gen':>12}{'TPR@1% para':>13}{'TPR@0.1% para':>15}{'AUROC para':>12}"
          f"{'pos gen':>9}{'pos para':>10}{'neg':>8}")
    for name in sels:
        g, pa = results[name]["generated"], results[name]["paraphrased"]
        print(f"{name:<22}{g['tpr_at_1pct_fpr']:>12.3f}{pa['tpr_at_1pct_fpr']:>13.3f}{pa['tpr_at_0.1pct_fpr']:>15.3f}"
              f"{pa['auroc']:>12.4f}{g['pos_mean']:>9.3f}{pa['pos_mean']:>10.3f}{g['neg_mean']:>8.3f}")
    print("saved to", out)


if __name__ == "__main__":
    main()
