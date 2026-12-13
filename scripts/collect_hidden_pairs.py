"""Collect fine-tuned hidden states h_ft for the same prefixes whose M_0 hidden states h_0 were
computed with the OpenStamp repo's scripts/generate_hidden_states.py, giving (h_0, h_ft) pairs.

For each --steps value, M_w + the LoRA adapter at <ft_dir>/checkpoint-<step> (merged) is run on
the first --num_rows prefixes of prefixes.pt. We keep the last hidden state at each prefix's last
token, computed exactly like h_0 (same prefix-tree batching as the repo's
scripts/generate_hidden_states.py). Step 0 = M_w itself: its body equals M_0's, so h at step 0
must match the stored h_0, and we check that.

Outputs (in --out_dir):
  h_ft_step<step>.pt   (num_rows x 4096, bf16)
  meta.json            (rows, steps, checks)
"""

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from finetunestamp.paths import BASELINE_SELECTOR, OPENSTAMP_REPO, WORK  # noqa: E402,F401
from finetunestamp.wm_utils import get_device, load_finetuned, load_tokenizer  # noqa: E402

REPRO = f"{WORK}/prefixes/openwebtext_Llama-2-7b-hf"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prefixes", default=f"{REPRO}/prefixes.pt")
    p.add_argument("--h0", default=f"{REPRO}/hidden_states.pt", help="Stored M_0 hidden states (for the step-0 check).")
    p.add_argument("--num_rows", type=int, default=300_000, help="Use prefix rows [0, num_rows).")
    p.add_argument("--tokenizer", default="meta-llama/Llama-2-7b-hf")
    p.add_argument("--wm_model", default="openstamp/llama2-7b-openstamp-L254-delta1.0-gamma0.25")
    p.add_argument("--selector", default=None,
                   help="Selector .pth or 'baseline' (released, downloaded). Selector .pth the run in --ft_dir started from (M_0 + G A built in memory). "
                        "Default: the released checkpoint --wm_model. Only lm_head differs, so h is unaffected "
                        "at step 0, but the merged lm_head LoRA expects the right base.")
    p.add_argument("--ft_dir", default=f"{WORK}/ft/owt_baseline")
    p.add_argument("--steps", default="0,250,1000,2500")
    p.add_argument("--adapter_part", default="all", choices=["all", "internal", "lm_head"])
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", default=f"{WORK}/pairs/owt_ft")
    return p.parse_args()


# ---- copied verbatim from the OpenStamp repo's scripts/generate_hidden_states.py (MIT License,
# ---- Copyright (c) 2024 The OpenStamp Authors; full notice in LICENSE) -------------------------
# (not imported, because that module's `from src.utils import ...` clashes with our own `src`)
def build_prefix_tree(all_input_ids, pad_token_id):
    pad_mask = (all_input_ids != pad_token_id)
    lengths = pad_mask.sum(dim=1)
    trie = {}
    prefix_to_indices = defaultdict(list)
    for idx in range(all_input_ids.size(0)):
        length = lengths[idx].item()
        seq = tuple(all_input_ids[idx, :length].tolist())
        prefix_to_indices[seq].append((idx, length))
        node = trie
        for token in seq:
            node = node.setdefault(token, {})
        node.setdefault("__end__", True)
    return trie, prefix_to_indices


def get_maximal_prefixes(trie):
    maximal = []

    def count_leaf_paths(node):
        children = [k for k in node if k != "__end__"]
        if not children:
            return 1
        return sum(count_leaf_paths(node[k]) for k in children)

    total = count_leaf_paths(trie)
    pbar = tqdm(total=total, desc="Finding maximal prefixes")

    def dfs(node, path):
        children = [k for k in node if k != "__end__"]
        if not children:
            maximal.append(tuple(path))
            pbar.update(1)
        else:
            for k in children:
                dfs(node[k], path + [k])

    dfs(trie, [])
    pbar.close()
    return maximal


def map_subprefixes_to_longest(prefix_to_indices, longest_prefixes):
    prefix_to_source = {}
    with tqdm(total=len(prefix_to_indices), desc="Mapping subprefixes") as pbar:
        for long_prefix in longest_prefixes:
            for sublen in range(1, len(long_prefix) + 1):
                sub = long_prefix[:sublen]
                if sub in prefix_to_indices and sub not in prefix_to_source:
                    prefix_to_source[sub] = long_prefix
                    pbar.update(1)
    return prefix_to_source


@torch.no_grad()
def compute_hidden_states(model, tokenizer, all_input_ids, longest_prefixes, prefix_to_indices,
                          prefix_to_source, hidden_size, batch_size):
    index_to_hidden = torch.zeros(all_input_ids.size(0), hidden_size, dtype=torch.bfloat16)
    source_prefix_to_indices = defaultdict(list)
    for sub_prefix in prefix_to_source:
        source_prefix = prefix_to_source[sub_prefix]
        source_prefix_to_indices[source_prefix].extend(prefix_to_indices[sub_prefix])
    pbar = tqdm(total=len(longest_prefixes), desc="Computing hidden states")
    for i in range(0, len(longest_prefixes), batch_size):
        batch = longest_prefixes[i:i + batch_size]
        lengths = torch.tensor([len(p) for p in batch])
        max_len = lengths.max().item()
        input_ids = torch.full((len(batch), max_len), tokenizer.pad_token_id, dtype=torch.long)
        for j, prefix in enumerate(batch):
            input_ids[j, :len(prefix)] = torch.tensor(prefix, dtype=torch.long)
        input_ids = input_ids.cuda()
        attention_mask = (input_ids != tokenizer.pad_token_id).long().cuda()
        outputs = model.model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        logits = outputs.last_hidden_state  # (B, T, H)
        for j, prefix in enumerate(batch):
            prefix_tuple = tuple(prefix)
            for orig_idx, true_len in source_prefix_to_indices[prefix_tuple]:
                index_to_hidden[orig_idx] = logits[j, true_len - 1].cpu()
        pbar.update(len(batch))
    pbar.close()
    return index_to_hidden
# -----------------------------------------------------------------------------------------------


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = get_device()
    if device != "cuda":
        raise RuntimeError("needs a GPU (compute_hidden_states uses .cuda())")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print("config:", json.dumps(vars(args), indent=2), flush=True)

    tok = load_tokenizer(args.tokenizer)
    ids = torch.load(args.prefixes)[:args.num_rows]
    print(f"prefixes: {tuple(ids.shape)}", flush=True)

    # The prefix tree depends only on the token ids, so build it once for all steps
    trie, p2i = build_prefix_tree(ids, tok.pad_token_id)
    assert sum(len(v) for v in p2i.values()) == ids.size(0)
    longest = get_maximal_prefixes(trie)
    p2s = map_subprefixes_to_longest(p2i, longest)
    assert len(p2s) == len(p2i)
    del trie
    print(f"{len(longest):,} maximal prefixes cover {ids.size(0):,} rows", flush=True)

    meta_path = out / "meta.json"
    meta = json.load(open(meta_path)) if meta_path.exists() else {}
    meta.update({"prefixes": args.prefixes, "num_rows": args.num_rows, "wm_model": args.wm_model,
                 "ft_dir": args.ft_dir, "adapter_part": args.adapter_part, "selector": args.selector})
    meta.setdefault("steps", {})

    for step in [int(s) for s in args.steps.split(",")]:
        path = out / f"h_ft_step{step}.pt"
        if path.exists():
            print(f"[step {step}] exists, skipping", flush=True)
            continue
        t0 = time.time()
        print(f"[step {step}] loading model", flush=True)
        model = load_finetuned(args.wm_model, args.ft_dir, step, device, args.adapter_part, args.selector)
        h = compute_hidden_states(model, tok, ids, longest, p2i, p2s, model.config.hidden_size, args.batch_size)
        assert not torch.any(torch.all(h == 0, dim=1)), "some hidden states were not filled"
        torch.save(h, path)
        info = {"seconds": round(time.time() - t0, 1)}
        # step 0: correctness check (should be ~0 / ~1); later steps: size of the fine-tuning drift
        if True:
            h0 = torch.load(args.h0, mmap=True)[:args.num_rows].float()
            d = h.float() - h0
            info["vs_stored_h0"] = {
                "rel_diff": float(d.norm() / h0.norm()),
                "cos_mean": float(torch.nn.functional.cosine_similarity(h.float(), h0, dim=1).mean()),
            }
            del h0, d
        meta["steps"][str(step)] = info
        print(f"[step {step}] saved {path} {info}", flush=True)
        json.dump(meta, open(meta_path, "w"), indent=2)
        del model, h
        torch.cuda.empty_cache()
    print("done", flush=True)


if __name__ == "__main__":
    main()
