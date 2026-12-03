#!/usr/bin/env bash
# S1v2 on Jarvislabs, step 1: install pinned libraries and download the base model from Kaggle's signed links.
# Run from the folder holding urls.tsv (written by the owner-side prep; links expire after 3 days).
set -euo pipefail
cd "$(dirname "$0")"
pip install -q -r s1v2_requirements.txt
mkdir -p base
while IFS=$'\t' read -r name url; do
  [ -s "base/$name" ] || curl -sSfL --retry 3 -o "base/$name" "$url"
done < urls.tsv
ls -l base
python -c "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'gpu', torch.cuda.get_device_name(0))"
