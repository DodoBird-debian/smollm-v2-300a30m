#!/usr/bin/env bash
set -euo pipefail

# Reproducibly download SmolLM-v2-300A30M checkpoint release from GitHub Releases.
# Usage:
#   ./scripts/download_checkpoint.sh --weights   # ~1.20 GB inference weights only
#   ./scripts/download_checkpoint.sh --full      # ~2.50 GB full resumable checkpoint (weights + optimizers + RNG + cursor)

REPO="DodoBird-debian/smollm-v2-300a30m"
TAG="${TAG:-v0.3-450m}"
MODE="${1:---weights}"
OUT_DIR="runs/smollm2_300m"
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
        fetch "smollm2_300m_450m_weights_fp32.pt" "${OUT_DIR}/smollm2_300m_450m_weights_fp32.pt"
        (cd "$OUT_DIR" && grep "smollm2_300m_450m_weights_fp32.pt" SHA256SUMS.txt | sha256sum -c -)
        echo "Ready for inference! Run:"
        echo "  .venv/bin/python scripts/sample.py --checkpoint ${OUT_DIR}/smollm2_300m_450m_weights_fp32.pt --tokenizer tokenizer/tokenizer.json"
        ;;
    --full)
        fetch "smollm2_300m_450m_latest.pt.part_aa" "${OUT_DIR}/smollm2_300m_450m_latest.pt.part_aa"
        fetch "smollm2_300m_450m_latest.pt.part_ab" "${OUT_DIR}/smollm2_300m_450m_latest.pt.part_ab"
        fetch "metrics.jsonl" "${OUT_DIR}/metrics.jsonl"
        (cd "$OUT_DIR" && grep "part_" SHA256SUMS.txt | sha256sum -c -)
        echo "Reassembling full resumable checkpoint -> ${OUT_DIR}/latest.pt..."
        cat "${OUT_DIR}"/smollm2_300m_450m_latest.pt.part_* > "${OUT_DIR}/latest.pt"
        EXPECTED=$(grep "smollm2_300m_450m_latest.pt$" "${OUT_DIR}/SHA256SUMS.txt" | awk '{print $1}')
        ACTUAL=$(sha256sum "${OUT_DIR}/latest.pt" | awk '{print $1}')
        if [ "$EXPECTED" != "$ACTUAL" ]; then
            echo "ERROR: SHA256 mismatch on reassembled latest.pt ($ACTUAL != $EXPECTED)" >&2
            exit 1
        fi
        rm -f "${OUT_DIR}"/smollm2_300m_450m_latest.pt.part_*
        echo "Verified exact SHA256! Ready to resume training from step 13,734 (exact 450,000,000 tokens) via:"
        echo "  ./scripts/resume_train.sh"
        ;;
    *)
        echo "Usage: $0 [--weights | --full]" >&2
        exit 1
        ;;
esac
