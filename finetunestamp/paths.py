"""Default locations. Override with environment variables instead of editing code:

  FINETUNESTAMP_WORK  root for every large artifact (data, hidden states, checkpoints, results);
                      default ./work inside the repository. Needs roughly 150 GB.
  OPENSTAMP_REPO      clone of https://github.com/mb-14/openstamp (default ./third_party/openstamp).

Hugging Face models and datasets go to the usual HF cache (set HF_HUB_CACHE to move it).
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("FINETUNESTAMP_WORK", REPO_ROOT / "work"))
OPENSTAMP_REPO = Path(os.environ.get("OPENSTAMP_REPO", REPO_ROOT / "third_party" / "openstamp"))

# Released OpenStamp Llama-2-7B watermark on the HF Hub. Its selector A_base (selector_matrix.pth,
# named in the checkpoint's watermark_config.json) is downloaded on first use: every script accepts
# the keyword "baseline" wherever it takes a selector path.
WM_MODEL = "openstamp/llama2-7b-openstamp-L254-delta1.0-gamma0.25"
BASE_MODEL = "meta-llama/Llama-2-7b-hf"
BASELINE_SELECTOR = "baseline"
