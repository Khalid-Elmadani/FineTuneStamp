"""Build the C4 RealNewsLike detection prompts used throughout the paper.

Mirrors the OpenStamp repo's encode(): stream the C4 RealNewsLike validation split, keep documents
with >= prompt_length + max_tokens tokens, truncate to that length; the prompt is the first
prompt_length tokens (incl. BOS) and the human continuation (the negatives) is the remaining
max_tokens tokens. The first --num_prompts qualifying documents of the stream are kept, in order.

Output: JSONL with {"prompt_text", "human_text"} per line. CPU only (tokenizer).

  python scripts/build_c4_prompts.py            # -> $FINETUNESTAMP_WORK/data/c4_realnewslike_val_prompts.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from finetunestamp.paths import BASE_MODEL, WORK  # noqa: E402
from finetunestamp.wm_utils import load_tokenizer  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokenizer", default=BASE_MODEL)
    p.add_argument("--num_prompts", type=int, default=512)
    p.add_argument("--prompt_length", type=int, default=50)
    p.add_argument("--max_tokens", type=int, default=200)
    p.add_argument("--out", default=str(WORK / "data" / "c4_realnewslike_val_prompts.jsonl"))
    return p.parse_args()


def main():
    args = parse_args()
    print("config:", json.dumps(vars(args), indent=2), flush=True)
    from datasets import load_dataset
    tokenizer = load_tokenizer(args.tokenizer)
    min_len = args.prompt_length + args.max_tokens
    ds = load_dataset("allenai/c4", "realnewslike", split="validation", streaming=True)
    rows = []
    for ex in ds:
        ids = tokenizer(ex["text"], truncation=True, max_length=min_len)["input_ids"]
        if len(ids) < min_len:
            continue
        text = tokenizer.decode(ids, skip_special_tokens=True)
        prompt_ids = tokenizer(text, truncation=True, max_length=args.prompt_length)["input_ids"]
        rows.append({"prompt_text": tokenizer.decode(prompt_ids, skip_special_tokens=True),
                     "human_text": tokenizer.decode(ids[args.prompt_length:], skip_special_tokens=True)})
        if len(rows) >= args.num_prompts:
            break
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} prompts to {out}", flush=True)


if __name__ == "__main__":
    main()
