#!/usr/bin/env bash
# Compatibility wrapper -> delegates to unified OS-VDKL v2 pipeline (qwen25_coder_1.5b preset).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
exec bash "${ROOT}/scripts/run_os_vdkl.sh" --preset qwen25_coder_1.5b "$@"
