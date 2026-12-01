#!/usr/bin/env bash
# Download a corpus of small C programs (not stored in this repo; it is GPL-3.0 licensed).
set -e
git clone --depth 1 https://github.com/TheAlgorithms/C.git corpus
echo "C files: $(find corpus -name '*.c' | wc -l)"
