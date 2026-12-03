#!/usr/bin/env bash
# S1v2 on Jarvislabs, step 2: after setup finishes, smoke run (2 sequences), then the two full trainings.
# Stops at the first failure. Each stage logs to its own file; DONE_<stage> marks success.
set -euo pipefail
cd "$(dirname "$0")"
while pgrep -f s1v2_jarvis_setup.sh > /dev/null; do sleep 20; done
grep -q '^torch ' setup.log || { echo 'setup did not finish cleanly' > FAILED; exit 1; }
rm -rf out_smoke out_a out_b DONE_* FAILED
# Each stage must succeed before the next starts (a failed stage leaves FAILED and stops the chain).
python s1v2_train.py --data train.jsonl --base base --alpha 32 --out out_smoke --limit 2 > smoke.log 2>&1 || { echo smoke > FAILED; exit 1; }
touch DONE_smoke
python s1v2_train.py --data train.jsonl --base base --alpha 32 --out out_a > train_a.log 2>&1 || { echo a > FAILED; exit 1; }
touch DONE_a
python s1v2_train.py --data train.jsonl --base base --alpha 16 --out out_b > train_b.log 2>&1 || { echo b > FAILED; exit 1; }
touch DONE_b
