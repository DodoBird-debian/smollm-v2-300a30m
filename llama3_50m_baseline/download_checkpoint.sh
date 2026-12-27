#!/usr/bin/env bash
set -euo pipefail

# Reproducibly download the Separate 50M Dense 40L Comparison checkpoint (@ 100M tokens)
# from GitHub Releases and verify SHA256.
#
# Usage:
#   ./llama3_50m_baseline/download_checkpoint.sh --weights   # ~192 MB FP32 inference weights
#   ./llama3_50m_baseline/download_checkpoint.sh --full      # ~577 MB full resumable checkpoint (weights + AdamW + RNG + cursor)

REPO="DodoBird-debian/smollm-v2-300a30m"
TAG="${TAG:-baseline-50m-100m}"
MODE="${1:---weights}"
OUT_DIR="llama3_50m_baseline/runs/llama3_50m_300m"
mkdir -p "$OUT_DIR"

BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
fetch() {
    local file="$1"
    local dest="$2"
    echo "Downloading ${file}..."
    if command -v gh >/dev/null 2>&1; then
        gh release download "$TAG" -R "$REPO" -p "$file" -D "$(dirname "$dest")" --clobber
    else
        curl -fL --retry 3 -o "$dest" "${BASE_URL}/${file}"
    fi
}

fetch "SHA256SUMS.txt" "${OUT_DIR}/SHA256SUMS.txt"

case "$MODE" in
    --weights)
        fetch "llama3_50m_100m_weights_fp32.pt" "${OUT_DIR}/llama3_50m_100m_weights_fp32.pt"
        (cd "$OUT_DIR" && grep "llama3_50m_100m_weights_fp32.pt" SHA256SUMS.txt | sha256sum -c -)
        echo "Ready for inference! Run:"
        echo "  .venv/bin/python -m llama3_50m_baseline.inference --checkpoint ${OUT_DIR}/llama3_50m_100m_weights_fp32.pt --tokenizer tokenizer/tokenizer.json"
        ;;
    --full)
        fetch "llama3_50m_100m_full_resumable.pt" "${OUT_DIR}/llama3_50m_100m_full_resumable.pt"
        fetch "llama3_50m_metrics_100m.jsonl" "${OUT_DIR}/llama3_50m_metrics_100m.jsonl"
        (cd "$OUT_DIR" && grep -E "llama3_50m_100m_full_resumable\.pt|llama3_50m_metrics_100m\.jsonl" SHA256SUMS.txt | sha256sum -c -)
        cp "${OUT_DIR}/llama3_50m_100m_full_resumable.pt" "${OUT_DIR}/snapshot-100000000.pt"
        cp "${OUT_DIR}/llama3_50m_100m_full_resumable.pt" "${OUT_DIR}/latest.pt"
        cp "${OUT_DIR}/llama3_50m_metrics_100m.jsonl" "${OUT_DIR}/metrics.jsonl"
        echo "Verified exact SHA256! Ready to evaluate or resume from step 3,052 (exact 100,000,000 tokens)."
        ;;
    *)
        echo "Usage: $0 [--weights | --full]" >&2
        exit 1
        ;;
esac
