#!/usr/bin/env bash
# One command:  ./run_all.sh            (closed-loop flights, local open-weights TabPFN on CPU, ~40 min on 2 cores)
#               TABPFN_TOKEN=... ./run_all.sh   (also runs the TabPFN-4 / TabPFN-3.5 API comparison, a few thousand tokens)
set -euo pipefail
cd "$(dirname "$0")"
pip install -q -r requirements.txt
export PYTHONPATH=src OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export TABPFN_CLIENT_ASYNC_POLL_TIMEOUT=${TABPFN_CLIENT_ASYNC_POLL_TIMEOUT:-1050}
mkdir -p results/traces video
python -u src/run_experiment.py --methods none dob ridge lgbm lgbm_hist tabpfn_v2 tabpfn_hist --seeds 0 1 2 3 4 --out results/closed_loop_a.csv
if [ -n "${TABPFN_TOKEN:-}" ]; then python -u src/offline_models.py --api; else python -u src/offline_models.py; fi
python src/analyze.py
python src/make_video.py --seed 1 --learner tabpfn_hist --gif      # results/tabby_limbs.gif
python src/make_video.py --seed 1 --learner tabpfn_hist            # video/tabby_limbs.mp4
