"""Shared helpers: prompts, generation, OpenStamp detector, detection metrics."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from finetunestamp.paths import OPENSTAMP_REPO as DEFAULT_OPENSTAMP_REPO, WM_MODEL


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_tokenizer(name):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"  # the OpenStamp LLR detector assumes right padding
    return tok


def load_lm(name, device):
    from transformers import AutoModelForCausalLM
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    return AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map=device).eval()


# Key of the released OpenStamp Llama-2-7B watermark (its watermark_config.json). Watermarks
# built from our own selectors reuse this key so that only the selector differs.
WM_KEY = {"delta": 1.0, "gamma": 0.25, "seed": 15485863}
BASE_MODEL = "meta-llama/Llama-2-7b-hf"


def load_selector(spec, wm_repo=WM_MODEL):
    """Selector matrix A (L x d). spec: a .pth path, a tensor, or "baseline" = the released selector,
    downloaded from the watermarked checkpoint `wm_repo` on the HF Hub (see watermark_config.json)."""
    if isinstance(spec, torch.Tensor):
        return spec
    if str(spec) == "baseline":
        from huggingface_hub import hf_hub_download
        cfg = json.load(open(hf_hub_download(wm_repo, "watermark_config.json")))
        spec = hf_hub_download(wm_repo, cfg["selector_matrix_path"])
    return torch.load(spec, map_location="cpu")


@torch.no_grad()
def apply_selector_watermark(model, tokenizer, selector, delta=WM_KEY["delta"], gamma=WM_KEY["gamma"],
                             seed=WM_KEY["seed"]):
    """Turn M_0 into M_w in place: lm_head <- U + G A (A = selector, L x d). Returns model."""
    selector = load_selector(selector)
    det = build_openstamp(model, tokenizer, selector, delta, gamma, seed)
    model.lm_head.weight.copy_(det.augmented_unembedding)
    del det
    return model


def load_wm_lm(wm_model, device, selector=None, tokenizer=None, base_model=BASE_MODEL):
    """The watermarked model: the released checkpoint `wm_model`, or, if `selector` (path) is
    given, M_0 = `base_model` with lm_head U + G A built in memory using WM_KEY ("baseline" = the released A)."""
    if selector is None:
        return load_lm(wm_model, device)
    model = load_lm(base_model, device)
    return apply_selector_watermark(model, tokenizer or load_tokenizer(base_model), selector)


def load_finetuned(wm_model, ft_dir, step, device, adapter_part="all", selector=None):
    """M_w with the LoRA adapter at <ft_dir>/checkpoint-<step> merged (step 0 = M_w itself).
    adapter_part: 'all' | 'internal' (attn/MLP only) | 'lm_head' (lm_head only); dropped
    adapters are disabled by zeroing their LoRA B matrices before merging.
    selector: optional selector path; M_w is then M_0 + G A built in memory (see load_wm_lm)."""
    model = load_wm_lm(wm_model, device, selector)
    if step <= 0:
        return model
    from peft import PeftModel
    from peft.tuners.lora import LoraLayer
    model = PeftModel.from_pretrained(model, str(Path(ft_dir) / f"checkpoint-{step}"))
    n_kept = n_zeroed = 0
    for name, mod in model.named_modules():
        if not isinstance(mod, LoraLayer):
            continue
        is_head = name.split(".")[-1] == "lm_head"
        keep = (adapter_part == "all"
                or (adapter_part == "lm_head" and is_head)
                or (adapter_part == "internal" and not is_head))
        if keep:
            n_kept += 1
        else:
            with torch.no_grad():
                for b in mod.lora_B.values():
                    b.weight.zero_()  # B = 0  =>  delta W = B A = 0
            n_zeroed += 1
    print(f"  adapter_part={adapter_part}: kept {n_kept} LoRA modules, zeroed {n_zeroed}", flush=True)
    if n_kept == 0:
        raise RuntimeError("no LoRA modules kept; check adapter_part / checkpoint targets")
    return model.merge_and_unload().eval()


def load_prompts(path, n):
    """Cached C4 RealNewsLike prompts (built by scripts/build_c4_prompts.py)."""
    rows = [json.loads(l) for l in Path(path).open()]
    if len(rows) < n:
        raise ValueError(f"{path} has {len(rows)} prompts < {n}; rebuild it with a larger cache")
    return rows[:n]


@torch.no_grad()
def generate(model, tokenizer, prompts, device, batch_size=32, max_tokens=200, temperature=1.0):
    """Fixed-length sampled continuations (OpenStamp setup: top_k=0, top_p=1)."""
    tokenizer.padding_side = "left"
    outs = []
    try:
        for i in range(0, len(prompts), batch_size):
            enc = tokenizer(prompts[i:i + batch_size], return_tensors="pt", padding=True).to(device)
            gen = model.generate(
                **enc, do_sample=True, temperature=temperature, top_k=0, top_p=1.0,
                max_new_tokens=max_tokens, min_new_tokens=max_tokens,
                pad_token_id=tokenizer.eos_token_id,
            )
            outs.extend(tokenizer.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True))
            print(f"  generated {len(outs)}/{len(prompts)}", flush=True)
    finally:
        tokenizer.padding_side = "right"
    return outs


def build_openstamp(base_model, tokenizer, selector, delta, gamma, seed,
                    openstamp_repo=DEFAULT_OPENSTAMP_REPO):
    """OpenStamp object in Detect mode (base_model is NOT modified).
    .augmented_unembedding is the watermarked lm_head U + G (S P); .unembedding is U."""
    src_dir = str(Path(openstamp_repo) / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from openstamp import OpenStamp, Mode  # repo's src/openstamp.py
    selector = selector.to(torch.bfloat16)  # the repo's green-list matrix G is bf16 (no-op for our selectors)
    return OpenStamp.from_config(
        delta=delta, gamma=gamma, seed=seed, final_weight=selector,
        model=base_model, tokenizer=tokenizer, unembedding_param_name="lm_head", mode=Mode.Detect,
    )


def build_detector(base_model, tokenizer, wm_repo, openstamp_repo=DEFAULT_OPENSTAMP_REPO):
    """OpenStamp LLR detector from M_0 + the key shipped with the watermarked checkpoint."""
    from huggingface_hub import hf_hub_download
    cfg = json.load(open(hf_hub_download(wm_repo, "watermark_config.json")))
    selector = load_selector("baseline", wm_repo)
    det = build_openstamp(base_model, tokenizer, selector, cfg["delta"], cfg["gamma"], cfg["seed"],
                          openstamp_repo)
    return det, cfg


@torch.no_grad()
def oracle_ppl(oracle, tokenizer, prompts, continuations, device, batch_size=16):
    """Per-sample perplexity of the continuation given the prompt under an oracle LM
    (prompt tokens are not scored), as in the OpenStamp repo's evaluate_ppl.py."""
    tokenizer.padding_side = "right"
    ppls = []
    for i in range(0, len(prompts), batch_size):
        ps, cs = prompts[i:i + batch_size], continuations[i:i + batch_size]
        full = [p + c for p, c in zip(ps, cs)]
        enc = tokenizer(full, return_tensors="pt", padding=True).to(device)
        n_prompt = [len(tokenizer(p)["input_ids"]) for p in ps]
        labels = enc.input_ids.clone()
        labels[enc.attention_mask == 0] = -100
        for j, n in enumerate(n_prompt):
            labels[j, :n] = -100
        logits = oracle(**enc).logits[:, :-1].float()
        tgt = labels[:, 1:]
        nll = torch.nn.functional.cross_entropy(logits.transpose(1, 2), tgt, ignore_index=-100, reduction="none")
        mask = (tgt != -100).float()
        ppls.extend(torch.exp((nll * mask).sum(1) / mask.sum(1).clamp(min=1)).cpu().tolist())
    return ppls


def score_texts(detector, texts, batch_size=8):
    detector.tokenizer.padding_side = "right"
    return torch.cat([detector.score_text_batch(texts[i:i + batch_size])
                      for i in range(0, len(texts), batch_size)]).numpy()


def detection_metrics(pos, neg):
    """AUROC and TPR at fixed FPRs (linear interpolation of the ROC, as in the OpenStamp repo)."""
    from sklearn.metrics import roc_auc_score, roc_curve
    pos, neg = np.asarray(pos), np.asarray(neg)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    s = np.r_[pos, neg]
    fpr, tpr, _ = roc_curve(y, s)
    return {
        "auroc": float(roc_auc_score(y, s)),
        "tpr_at_1pct_fpr": float(np.interp(0.01, fpr, tpr)),
        "tpr_at_0.1pct_fpr": float(np.interp(0.001, fpr, tpr)),
        "tpr_at_zero_fpr": float((pos > neg.max()).mean()),
        "pos_mean": float(pos.mean()), "pos_std": float(pos.std()),
        "neg_mean": float(neg.mean()), "neg_std": float(neg.std()),
        "n_pos": int(len(pos)), "n_neg": int(len(neg)),
    }
