"""Run the OpenStamp repo's scripts/preprocess.py unchanged, with two fixes for datasets 5.0:

1. Thread-safety: preprocess.py uses ONE fast tokenizer both in the streaming
   `dataset.filter(filter_length)` (which datasets 5.0 runs in a background thread) and in the
   main loop with truncation=True. Concurrent use of a Rust tokenizer raises
   "RuntimeError: Already borrowed". Here the filter gets its own tokenizer instance, which gives
   the same token counts.
2. Exit: the streaming parquet reader can hang or abort at interpreter shutdown, so we exit hard
   once prefixes.pt is saved.

All command-line arguments are passed to preprocess.py as-is, e.g.
  python scripts/prepare_prefixes.py \
      --model-name meta-llama/Llama-2-7b-hf --total 1000 --output-root work/prefixes
"""

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from finetunestamp.paths import OPENSTAMP_REPO, WORK  # noqa: E402


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--repo", default=str(OPENSTAMP_REPO))
    known, rest = pre.parse_known_args()
    repo = str(Path(known.repo).resolve())
    if not (Path(repo) / "scripts" / "preprocess.py").exists():
        sys.exit(f"OpenStamp repository not found at {repo}: clone https://github.com/mb-14/openstamp there "
                 "(see README, Setup) or pass --repo / set OPENSTAMP_REPO.")
    sys.path.insert(0, repo)
    os.chdir(repo)

    import scripts.preprocess as pp  # the repo's module, unchanged

    sys.argv = [pp.__file__] + rest
    args = pp.parse_args()
    print("preprocess args:", vars(args), flush=True)

    filter_tokenizer = pp.prepare_tokenizer(args.model_name)  # separate instance for the filter thread

    def filter_length_threadsafe(example, tokenizer, max_seq_len):
        return len(filter_tokenizer(example["text"])["input_ids"]) >= max_seq_len

    pp.filter_length = filter_length_threadsafe  # collect_prefixes looks this up at call time

    tokenizer = pp.prepare_tokenizer(args.model_name)
    prefixes = pp.collect_prefixes(args, tokenizer)
    out = pp.save_prefixes(prefixes, args.dataset_name, args.model_name, args.output_root)
    print(f"Saved {prefixes.size(0)} prefixes to {out}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
