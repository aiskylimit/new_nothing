#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
wget -c -P data/raw/training/quora-duplicates/pair 'https://huggingface.co/datasets/sentence-transformers/quora-duplicates/resolve/41f699770310302022a4dd75d4cf903bfef9ea46/pair/train-00000-of-00001.parquet'
