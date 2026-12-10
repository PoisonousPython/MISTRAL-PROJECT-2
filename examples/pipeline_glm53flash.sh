#!/usr/bin/env bash
# Full GFDQ pipeline for zai-org/GLM-5.3-Flash.
# Prereqs: pip install -e .  +  llama.cpp built (llama-quantize, llama-imatrix)
# Hardware note: step 5 streams ~700 GB (BF16) - run on a machine with big disk;
#                imatrix steps are CPU-only and cheap.
set -euo pipefail

SRC_REPO_BF16="${SRC_REPO_BF16:-zai-org/GLM-5.3-Flash-BF16}"
SRC_GGUF="${SRC_GGUF:-GLM-5.3-Flash-BF16.gguf}"
QUANT_BIN="${QUANT_BIN:-build/bin/llama-quantize}"
PRESET="${PRESET:-GFD-Q4_K_XL}"

echo "== 1. discover public imatrices =="
gfdq imatrix discover --query "GLM-5.3-Flash GGUF" | head -20

echo "== 2. download imatrices found in known quant repos (edit as needed) =="
gfdq imatrix download --repo AtomicChat/GLM-5.3-Flash-GGUF --dest imatrices/ || true

echo "== 3. merge into one broader-coverage imatrix =="
gfdq imatrix merge imatrices/*.imatrix -o merged.imatrix

echo "== 4. plan the dynamic bit map (reads tensor list over HTTP, no full download) =="
gfdq plan --source "$SRC_REPO_BF16" --preset "$PRESET" --imatrix merged.imatrix

echo "== 5. quantize (long; needs the BF16 GGUF locally + ~2x disk) =="
gfdq quantize --source "$SRC_GGUF" --output "GLM-5.3-Flash-${PRESET}.gguf" \
  --imatrix merged.imatrix --binary "$QUANT_BIN"

echo "== done. see REPORT.md =="
