#!/usr/bin/env bash
# Full pipeline: corpus -> IR -> features + pass labels -> trained models + plots.
# On macOS with Homebrew LLVM:  export LLVM_BIN=/opt/homebrew/opt/llvm/bin
set -e
[ -d corpus ] || bash get_corpus.sh
python3 scripts/build_dataset.py corpus data/dataset.csv
python3 scripts/train.py data/dataset.csv results/
