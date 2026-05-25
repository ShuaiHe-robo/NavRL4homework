#!/bin/bash
# Start training script.
# Uses WANDB_API_KEY env var to avoid overwriting the conda environment's
# existing wandb login credentials stored in ~/.netrc.

set -e
export ISAACSIM_PATH=~/issacsim-2023/
# ── Fill in your wandb API key below ─────────────────────────────────────────
# Get your key from: https://wandb.ai/settings
WANDB_API_KEY=""
# ─────────────────────────────────────────────────────────────────────────────

if [ -z "$WANDB_API_KEY" ]; then
    echo "[Warning] WANDB_API_KEY is not set in this script."
    echo "          Training will proceed with whatever credentials are currently"
    echo "          active in the environment (or offline mode if configured)."
else
    export WANDB_API_KEY
    echo "[Info] Using WANDB_API_KEY from this script (not modifying ~/.netrc)."
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cd "$SCRIPT_DIR/training/scripts"
python train.py \
    headless=True \
    env.num_envs=1024 \
    wandb.mode=online