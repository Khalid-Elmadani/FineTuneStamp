# FineTuneStamp: Towards Fine-Tuning-Robust Watermarks for Open-Weight Language Models

Code for the paper *FineTuneStamp: Towards Fine-Tuning-Robust Watermarks for Open-Weight Language Models* (Khalid N. Elmadani, MBZUAI).

[OpenStamp](https://github.com/mb-14/openstamp) embeds a watermark in the unembedding of an open-weight model: `W = U + ΔW`, `ΔW = G·A`. Here the selector `A` reads the final hidden state and picks one of `K` keyed green lists. LoRA fine-tuning on unwatermarked text weakens this watermark. We show the cause: the fine-tuning does not erase `ΔW`; it shifts the hidden states, so the selector picks different green lists.

**FineTuneStamp** keeps OpenStamp's key and replaces only the selector. The new selector `A_new` is the closed-form least-squares solution of

```
min_A  E_clean ||A h − A_base h||²  +  w · E ||A h_aug − A_base h_0||²
  ⇒  A_new = A_base (S_h + w S_tgt)(S_h + w S_aug)^{-1}
```

The perturbed state `h_aug` comes from the hidden-state drift of a single fine-tuning run:

| Approach | Perturbed state `h_aug` |
|---|---|
| **pair** | real pairs, extrapolated: `h_0 + √s·d` |
| **drift** | noise with the drift's covariance |
| **noise** | isotropic noise of the same size (control) |

After solving, `A_new` is rescaled by one scalar so its mean top-1 score matches `A_base`. Building a selector takes minutes on a CPU once the hidden states are collected.

## Data and models

This repository contains code only. It ships no datasets, model weights, selectors, hidden states or results. Every input is downloaded from its original source when a script first needs it:

| What | Source | Downloaded by |
|---|---|---|
| Fine-tuning text | Skylion007/openwebtext, open-web-math/open-web-math, bigcode/starcoderdata (HF Hub, streamed) | `finetune_lora.py --prepare_data_only`, `build_domain_prompts.py`, `prepare_prefixes.py` |
| Detection prompts | allenai/c4, `realnewslike` validation split (HF Hub, streamed) | `build_c4_prompts.py` |
| Models | meta-llama/Llama-2-7b-hf, meta-llama/Llama-2-13b-hf, Qwen/Qwen2.5-14B-Instruct (HF Hub) | every script that loads them |
| Baseline watermark and its selector | openstamp/llama2-7b-openstamp-L254-delta1.0-gamma0.25 (HF Hub) | any script given `baseline` |
| OpenStamp code (detector, prefix and hidden-state scripts, paraphraser) | github.com/mb-14/openstamp | `git clone`, see Setup |

Everything else (packed data, prompts, hidden states, selectors, checkpoints, results, figures) is produced by the scripts under `$FINETUNESTAMP_WORK`. `.gitignore` keeps `work/`, `third_party/`, `*.pt` and `*.pth` out of git.

## Repository layout

```
finetunestamp/            shared library
  paths.py                default locations (FINETUNESTAMP_WORK, OPENSTAMP_REPO, model names)
  wm_utils.py             watermark construction, LoRA merging (incl. partial adapters), generation,
                          LLR detector, perplexity, detection metrics
scripts/
  build_c4_prompts.py     C4 RealNewsLike detection prompts (50-token prompt + 200 human tokens)
  build_domain_prompts.py held-out in-domain prompts (math / code), same encoding
  prepare_prefixes.py     OpenWebText prefixes via the OpenStamp repo's preprocess.py
  finetune_lora.py        data packing (--prepare_data_only) and LoRA fine-tuning
  collect_hidden_pairs.py (h_0, h_ft) hidden-state pairs from a fine-tuning run
  build_selectors.py      closed-form drift-aware selectors + the (w, s) sweep
  eval_detection.py       TPR@1%FPR over fine-tuning steps; --adapter_part for the failure modes
  eval_oracle_selector.py oracle-selector diagnostic
  eval_quality.py         detection, LLR gap, perplexity, AMI before fine-tuning
  eval_paraphrase.py      paraphrase robustness (OpenStamp's paraphraser, Qwen2.5-14B-Instruct)
  plot_failure_modes.py   quick matplotlib plot of the failure modes of one run
  collect_results.py      gathers every result into results.json and prints the paper's tables
  make_figures.py         the paper's figures as editable pgfplots code
```

Every script takes `--help`. Every GPU step ran on one NVIDIA A100 80GB.

## 1. Setup

### Environment

```bash
git clone https://github.com/Khalid-Elmadani/FineTuneStamp.git && cd FineTuneStamp
conda env create -f environment.yml          # Python 3.12, torch 2.11.0 (CUDA 12.8), transformers 5.13.1, peft 0.18.1
conda activate finetunestamp
```

`requirements.txt` pins the exact versions we used. If your driver does not support CUDA 12.8, install a matching `torch==2.11.0` build first and then run `pip install -r requirements.txt`.

### OpenStamp

We use code from the OpenStamp repository: its detector class (`src/openstamp.py`), its prefix and hidden-state scripts, and its paraphraser. Our results were produced at commit `dd95dce`:

```bash
git clone https://github.com/mb-14/openstamp third_party/openstamp
git -C third_party/openstamp checkout dd95dced1ee3898c40deb6ef44f124c4633df23d
```

### Hugging Face access

Accept the terms of these gated repositories, then log in with `huggingface-cli login`:

- `meta-llama/Llama-2-7b-hf`: the base model `M_0` and the detector.
- `meta-llama/Llama-2-13b-hf`: the perplexity oracle.
- `bigcode/starcoderdata`: the code fine-tuning data.

These are also used and are not gated:

- `openstamp/llama2-7b-openstamp-L254-delta1.0-gamma0.25`: the released watermarked model, our **Baseline**.
- `Qwen/Qwen2.5-14B-Instruct`: the paraphraser.
- Skylion007/openwebtext, open-web-math/open-web-math and allenai/c4.

### Where outputs go

Every output goes under `$FINETUNESTAMP_WORK`, which defaults to `./work`. The work directory needs about 200 GB. Most of that is LoRA checkpoints: about 8 GB per fine-tuning run, including optimizer state, and the paper uses 17 runs. Clean hidden states take 12 GB and the hidden-state pairs take 10 GB.

```bash
export FINETUNESTAMP_WORK=/path/to/large/disk/finetunestamp
export OPENSTAMP_REPO=$PWD/third_party/openstamp      # default; set it if you cloned elsewhere
export W=$FINETUNESTAMP_WORK                           # shorthand used below
```

## 2. Reproducing the paper

The commands below run in order. Steps marked **CPU** need no GPU; every other step needs one GPU. Steps that loop over checkpoints resume where they stopped if re-run.

### Run naming

| Item | Path | Values |
|---|---|---|
| Fine-tuning run | `$W/ft/<data>_<selector>` | `<data>`: `owt` (OpenWebText, same documents as the drift statistics), `owtdisj` (new OpenWebText documents), `owm` (OpenWebMath), `code` (StarCoder Python) |
| Evaluation | `$W/eval/<data>_<selector>_<prompts>[_<part>]` | `<prompts>`: `c4`, `math`, `code`. `<part>`: `internal`, `lm_head`, `oracle` |

`<selector>` is one of: `baseline`, `pair_w3_s4`, `pair_w0.3_s4`, `drift_w0.3_s4`, `noise_w0.1_s4`.

`collect_results.py` and `make_figures.py` rely on these names.

### Step 1: Prompts and fine-tuning data (CPU, needs internet)

```bash
python scripts/build_c4_prompts.py                      # $W/data/c4_realnewslike_val_prompts.jsonl

COMMON="--prepare_data_only --max_steps 2500 --per_device_train_batch_size 12 --gradient_accumulation_steps 4 --data_seed 739 --shuffle_buffer 10000"
python scripts/finetune_lora.py $COMMON --data_dir $W/data/owt_seq512                       # 62.7M tokens, 49k docs
SKIP=$(python -c "import json; print(json.load(open('$W/data/owt_seq512/prep_meta.json'))['n_docs'])")
python scripts/finetune_lora.py $COMMON --skip_docs $SKIP --data_dir $W/data/owtdisj_seq512  # the next docs of the same stream
python scripts/finetune_lora.py $COMMON --dataset_name open-web-math/open-web-math --data_dir $W/data/owm_seq512
python scripts/finetune_lora.py $COMMON --dataset_name bigcode/starcoderdata --hf_data_dir python \
    --text_field content --data_dir $W/data/code_seq512

# held-out in-domain prompts: the same shuffled stream, after the documents used for fine-tuning
nd() { python -c "import json; print(json.load(open('$1/prep_meta.json'))['n_docs'])"; }
python scripts/build_domain_prompts.py --dataset_name open-web-math/open-web-math \
    --skip_docs $(nd $W/data/owm_seq512) --out $W/data/owm_heldout_prompts.jsonl
python scripts/build_domain_prompts.py --dataset_name bigcode/starcoderdata --hf_data_dir python \
    --text_field content --skip_docs $(nd $W/data/code_seq512) --out $W/data/code_heldout_prompts.jsonl
```

### Step 2: Fine-tune the Baseline on OpenWebText (about 4 h)

Our LoRA setup follows OpenStamp's durability setup (its `finetuning/` config1):
- rank 16, alpha 32, dropout 0.1;
- adapters on q, k, v, o, gate, up, down **and lm_head**;
- Adafactor, learning rate 2e-5, cosine schedule, 10% warmup;
- bf16, batch 12×4, sequences of 512 tokens;
- 2,500 steps, with a checkpoint every 250 steps.

```bash
python scripts/finetune_lora.py --data_dir $W/data/owt_seq512 --output_dir $W/ft/owt_baseline
```

Without `--selector`, this fine-tunes the released checkpoint itself. With `--selector A.pth`, it builds `M_0 + G·A` in memory using the released key (δ=1, γ=0.25, seed 15485863), so only the selector differs.

### Step 3: Diagnosis (Section 4, Figure 2: failure modes and oracle)

Each evaluation takes about 1.5 h for all 11 checkpoints.

```bash
python scripts/eval_detection.py --ft_dir $W/ft/owt_baseline --steps all --selector_drift \
    --output_dir $W/eval/owt_baseline_c4
for PART in internal lm_head; do
  python scripts/eval_detection.py --ft_dir $W/ft/owt_baseline --steps all --selector_drift \
      --adapter_part $PART --negatives_from $W/eval/owt_baseline_c4 --output_dir $W/eval/owt_baseline_c4_$PART
done
python scripts/eval_oracle_selector.py --ft_dir $W/ft/owt_baseline --mode oracle \
    --steps 0,250,500,1000,1500,2000,2500 --negatives_from $W/eval/owt_baseline_c4 \
    --output_dir $W/eval/owt_baseline_c4_oracle
python scripts/plot_failure_modes.py --eval_root $W/eval --run owt_baseline_c4      # optional quick look
```

### Step 4: Hidden-state statistics (Table 1)

The clean `M_0` hidden states come from the OpenStamp repo's own pipeline:
- 1.5M last-token states of OpenWebText prefixes;
- the same prefixes OpenStamp's selector was trained on.

The pairs are the hidden states of the first 300k prefixes at checkpoints 250, 1000 and 2500 of the Step 2 run. Step 0 is checked against the stored `h_0`. Collecting them takes about 25 min per checkpoint.

```bash
python scripts/prepare_prefixes.py --model-name meta-llama/Llama-2-7b-hf --dataset-name Skylion007/openwebtext \
    --total 1000 --batch-size 128 --max-seq-len 256 --output-root $W/prefixes             # CPU, needs internet
(cd $OPENSTAMP_REPO && python -m scripts.generate_hidden_states --model meta-llama/Llama-2-7b-hf \
    --dataset_path $W/prefixes/openwebtext_Llama-2-7b-hf --total_samples 1500000 --batch_size 64)
python scripts/collect_hidden_pairs.py --ft_dir $W/ft/owt_baseline --num_rows 300000 \
    --steps 0,250,1000,2500 --out_dir $W/pairs/owt_ft
```

### Step 5: Build the selectors (CPU, about 2 min on 32 cores after a one-time cache)

```bash
python scripts/build_selectors.py --families pair,drift,noise --weights 0.03,0.1,0.3,1,3 --scales 1,4 \
    --min_fidelity 0.9 --out_dir $W/sweep
```

This writes:
- every swept selector, as `$W/sweep/selectors/<family>_w<w>_s<s>.pth`;
- `$W/sweep/sweep.json`, with fidelity and held-out agreement for each selector (Figure 3).

`w = 0` reproduces `A_base`, and the script asserts this.

The paper evaluates `pair_w3_s4`, `pair_w0.3_s4`, `drift_w0.3_s4` and `noise_w0.1_s4`. For pair, the automatic rule (fidelity ≥ 0.9, then the highest agreement) selects `w=1`. The paper evaluates the settings on either side of it instead; see Section 5.

### Step 6: Quality and strength before fine-tuning (Table 3, about 40 min)

```bash
S=$W/sweep/selectors; B=baseline      # "baseline" = the released selector, downloaded from the HF checkpoint
python scripts/eval_quality.py --selector baseline=$B --selector pair_w0.3_s4=$S/pair_w0.3_s4.pth \
    --selector drift_w0.3_s4=$S/drift_w0.3_s4.pth --selector noise_w0.1_s4=$S/noise_w0.1_s4.pth \
    --selector pair_w3_s4=$S/pair_w3_s4.pth --num_samples 500 --output_dir $W/quality
```

### Step 7: Fine-tune and evaluate every selector (Table 4, Figures 1, 4–6)

Each fine-tuning run takes about 4 h, and each evaluation about 1.5 h.

| Data | Selectors |
|---|---|
| `owt` | the four new selectors (the Baseline was run in Step 2) |
| `owtdisj`, `owm`, `code` | `baseline`, `pair_w3_s4`, `pair_w0.3_s4`, `drift_w0.3_s4` |

```bash
sel() { [ "$1" = baseline ] && echo $B || echo $S/$1.pth; }
run() {   # run <data> <selector>
  python scripts/finetune_lora.py --selector $(sel $2) --data_dir $W/data/$1_seq512 --output_dir $W/ft/$1_$2
  python scripts/eval_detection.py --selector $(sel $2) --ft_dir $W/ft/$1_$2 --steps all --selector_drift \
      --output_dir $W/eval/$1_$2_c4
}
for K in pair_w3_s4 pair_w0.3_s4 drift_w0.3_s4 noise_w0.1_s4; do run owt $K; done
for D in owtdisj owm code; do for K in baseline pair_w3_s4 pair_w0.3_s4 drift_w0.3_s4; do run $D $K; done; done

# in-domain prompts for the math and code models
for K in baseline pair_w3_s4 pair_w0.3_s4 drift_w0.3_s4; do
  python scripts/eval_detection.py --selector $(sel $K) --ft_dir $W/ft/owm_$K --steps all --selector_drift \
      --prompts_file $W/data/owm_heldout_prompts.jsonl --output_dir $W/eval/owm_${K}_math
  python scripts/eval_detection.py --selector $(sel $K) --ft_dir $W/ft/code_$K --steps all --selector_drift \
      --prompts_file $W/data/code_heldout_prompts.jsonl --output_dir $W/eval/code_${K}_code
done
```

### Step 8: In-domain diagnosis (Figure 5b)

```bash
STEPS=0,250,500,1000,1500,2000,2500
for K in baseline pair_w3_s4; do
  for X in owm:math code:code; do D=${X%:*}; P=${X#*:}; R=${D}_${K}_${P}
    for PART in internal lm_head; do
      python scripts/eval_detection.py --selector $(sel $K) --ft_dir $W/ft/${D}_$K --steps $STEPS --selector_drift \
          --prompts_file $W/data/${D}_heldout_prompts.jsonl --adapter_part $PART \
          --negatives_from $W/eval/$R --output_dir $W/eval/${R}_$PART
    done
    python scripts/eval_oracle_selector.py --selector $(sel $K) --ft_dir $W/ft/${D}_$K --mode oracle --steps $STEPS \
        --prompts_file $W/data/${D}_heldout_prompts.jsonl --negatives_from $W/eval/$R --output_dir $W/eval/${R}_oracle
  done
done
```

### Step 9: Paraphrase robustness (Table 5, about 3–5 h)

```bash
python scripts/eval_paraphrase.py --selector baseline=$B --selector pair_w3_s4=$S/pair_w3_s4.pth \
    --selector drift_w0.3_s4=$S/drift_w0.3_s4.pth --selector pair_w0.3_s4=$S/pair_w0.3_s4.pth \
    --num_samples 500 --output_dir $W/paraphrase
```

### Step 10: Tables and figures (CPU)

```bash
python scripts/collect_results.py      # $W/results.json + every table of the paper printed to stdout
python scripts/make_figures.py         # $W/figures/*.tex (pgfplots, data inline) + pgf_styles.tex
```

To use the figures in LaTeX, add `\input{pgf_styles.tex}` to the preamble and `\input{teaser.tex}` (and the others) inside a `figure` environment.

## Results

TPR@1%FPR averaged over steps 1,500–2,500, with 500 samples per setting (sampling error about ±0.02):

| Fine-tuning data → prompts | Baseline | Pair (w=3) | Pair (w=0.3) | Drift (w=0.3) | Noise (w=0.1) |
|---|---|---|---|---|---|
| OpenWebText (same docs) → C4 | 0.671 | **0.847** | 0.770 | 0.778 | 0.656 |
| OpenWebText (new docs) → C4 | 0.705 | **0.835** | 0.757 | 0.775 | – |
| OpenWebMath → C4 | 0.931 | **0.976** | 0.959 | 0.952 | – |
| OpenWebMath → math | 0.195 | **0.358** | 0.248 | 0.248 | – |
| StarCoder → C4 | 0.997 | 0.997 | 0.998 | 0.998 | – |
| StarCoder → code | 0.094 | 0.081 | 0.098 | 0.089 | – |

Before fine-tuning, every selector is detected at TPR ≥ 0.998, and perplexity under Llama-2-13B stays within 15.4–16.2 (Baseline 15.86).

## Notes

- **Baseline selector.** `A_base` is the released selector, `selector_matrix.pth` of the HF checkpoint `openstamp/llama2-7b-openstamp-L254-delta1.0-gamma0.25`. Pass the keyword `baseline` wherever a script takes a selector path, and it is downloaded on first use. It is identical to `saved_models_new/openwebtext_Llama-2-7b-hf_k254_.../selector_matrix.pth` in the OpenStamp repository.
- **Two ways to build the Baseline.** The OWT Baseline run fine-tunes the released checkpoint itself. The other Baseline runs build `M_0 + G·A_base` in memory. The two models match to bf16 precision.
- **Detector.** The detector is OpenStamp's length-normalized LLR. It uses `M_0`'s hidden states and the key; the fine-tuned model is never used for detection. Negatives are the human continuations of the same prompts.
- **Seeds and scale.** All results use one fine-tuning seed (42) and 500 prompts per setting.
- **Code from OpenStamp.** `collect_hidden_pairs.py` copies the prefix-batching code of OpenStamp's `scripts/generate_hidden_states.py` (MIT License; its notice is in `LICENSE`), so that `h_ft` is computed exactly like `h_0`.

## Citation

```bibtex
@misc{elmadani2026finetunestamp,
  title  = {FineTuneStamp: Towards Fine-Tuning-Robust Watermarks for Open-Weight Language Models},
  author = {Elmadani, Khalid N.},
  year   = {2026}
}
```

## License

The code is released under the [MIT License](LICENSE). The datasets and models it downloads keep their own licenses and terms of use (Llama 2 Community License, StarCoderData terms, C4/ODC-BY, etc.).
