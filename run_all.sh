#!/usr/bin/env bash
# Reproduce every reported number, table and figure from the three CSV files in data/.
# Total runtime ~4-5 h on an Apple M4 Max (MPS); the neural nets dominate.
set -euo pipefail
cd "$(dirname "$0")"

python -m src.run_baselines                              # uniform, prior, Markov, n-grams, template LR
python -m src.run_tabular --model lgbm                   # LightGBM on engineered features (5-fold)
python -m src.run_seq --model gru --epochs 30            # GRU, all 16 sensors
python -m src.run_seq --model gru --name gru_core --epochs 25 \
       --input_kw '{"sensor_idx":[0,1,2,3,4,5,6,7,8,9,10,11]}' --seed 7   # GRU without telemetry channels
python -m src.run_seq --model transformer --epochs 40 \
       --model_kw '{"dropout":0.2,"pos":"alibi"}' --train_kw '{"weight_decay":0.05,"lr":0.0015}'
python -m src.run_seq --model tcn --epochs 12 \
       --model_kw '{"dropout":0.3}' --train_kw '{"weight_decay":0.05}'
python -m src.ensemble --models gru gru_core transformer tcn lgbm --name ensemble --method stack   # final
python -m src.ensemble --models gru gru_core transformer tcn lgbm --name ensemble_geo --method geo  # comparison
python -m src.ensemble --models gru gru_core transformer tcn lgbm --calibrate_singles               # calibration vs diversity

python -m src.ablations --part gru                       # one-factor ablations on the dev fold
python -m src.ablations --part gbdt
python -m src.generate                                   # generative rollouts + diagnostics

jupyter nbconvert --to notebook --execute --inplace EventFlow.ipynb   # tables/figures from cached results
(cd report && python make_numbers.py && pdflatex -interaction=nonstopmode report.tex >/dev/null \
                && pdflatex -interaction=nonstopmode report.tex >/dev/null)
