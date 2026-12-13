"""Build a detection prompt set from any (streamed) HF text dataset, in the same format and with the
same encoding as the C4 RealNewsLike prompts (scripts/build_c4_prompts.py, mirroring OpenStamp's encode()):
keep docs with >= prompt_length + max_tokens tokens, truncate to that length, prompt = first
prompt_length tokens (incl. BOS), human completion = the remaining max_tokens tokens.

To keep the prompts out of the fine-tuning data, use the same shuffled stream as the fine-tuning
prep (same --data_seed / --shuffle_buffer) and --skip_docs = n_docs from its prep_meta.json.

Output: JSONL with {"prompt_text", "human_text"} per line (+ <out>.meta.json).

Example (held-out OpenWebMath prompts):
  python scripts/build_domain_prompts.py --dataset_name open-web-math/open-web-math \
      --skip_docs 28000 --out work/data/owm_heldout_prompts.jsonl
"""

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from finetunestamp.paths import BASELINE_SELECTOR, OPENSTAMP_REPO, WORK  # noqa: E402,F401
from finetunestamp.wm_utils import load_tokenizer  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset_name", required=True)
    p.add_argument("--hf_data_dir", default=None, help="e.g. 'python' for bigcode/starcoderdata")
    p.add_argument("--text_field", default="text")
    p.add_argument("--split", default="train")
    p.add_argument("--data_seed", type=int, default=739)
    p.add_argument("--shuffle_buffer", type=int, default=10_000)
    p.add_argument("--skip_docs", type=int, default=0)
    p.add_argument("--num_prompts", type=int, default=512)
    p.add_argument("--prompt_length", type=int, default=50)
    p.add_argument("--max_tokens", type=int, default=200)
    p.add_argument("--tokenizer", default="meta-llama/Llama-2-7b-hf")
    p.add_argument("--out", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    print("config:", json.dumps(vars(args), indent=2), flush=True)
    from datasets import load_dataset
    tok = load_tokenizer(args.tokenizer)
    extra = {"data_dir": args.hf_data_dir} if args.hf_data_dir else {}
    ds = load_dataset(args.dataset_name, split=args.split, streaming=True, **extra)
    ds = ds.shuffle(seed=args.data_seed, buffer_size=args.shuffle_buffer)
    if args.skip_docs:
        ds = ds.skip(args.skip_docs)

    min_len = args.prompt_length + args.max_tokens
    rows, n_seen = [], 0
    for ex in ds:
        n_seen += 1
        ids = tok(ex[args.text_field], truncation=True, max_length=min_len)["input_ids"]
        if len(ids) < min_len:
            continue
        text = tok.decode(ids, skip_special_tokens=True)
        prompt_ids = tok(text, truncation=True, max_length=args.prompt_length)["input_ids"]
        rows.append({"prompt_text": tok.decode(prompt_ids, skip_special_tokens=True),
                     "human_text": tok.decode(ids[args.prompt_length:], skip_special_tokens=True)})
        if len(rows) >= args.num_prompts:
            break
    if len(rows) < args.num_prompts:
        raise RuntimeError(f"only {len(rows)} prompts from {n_seen} docs")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    meta = {**vars(args), "docs_read_after_skip": n_seen, "n_prompts": len(rows)}
    json.dump(meta, open(str(out) + ".meta.json", "w"), indent=2)
    print(f"saved {len(rows)} prompts ({n_seen} docs read after skipping {args.skip_docs}) to {out}", flush=True)
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)  # streaming readers can hang at interpreter shutdown (datasets 5.0)


if __name__ == "__main__":
    main()
