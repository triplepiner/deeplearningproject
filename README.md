# EventFlow — Temporal Event Prediction (AI2210)

Next-event prediction from timestamped operational histories, scored by multiclass log loss.

| | 5-fold CV (test-like positions) | provided test set (n = 900) |
|---|---|---|
| uniform | 2.639 | 2.639 |
| transition table (previous event) | 1.775 | 1.807 |
| template logistic regression | 1.728 | 1.753 |
| smoothed 3-gram | 1.647 | 1.669 |
| LightGBM on ~350 engineered history features | 1.460 | 1.466 |
| Transformer (causal, ALiBi) | 1.452 | 1.482 |
| TCN (dilated causal conv) | 1.445 | 1.431 |
| GRU (best single model: 2nd seed, 25 epochs) | 1.437 | 1.460 |
| **final stacked ensemble (2×GRU + Transformer + TCN + LightGBM)** | **1.418** | **1.432** |

CV numbers for the ensemble are nested (the stacker is fitted on 4 folds and scored on the 5th). The test set has 900 labels, so its scores carry a ±0.04 standard error. The full numbers are in `results/experiment_log.csv` and in `report/report.pdf`.

## Repository layout

```
EventFlow.ipynb          main notebook (extends the course template): EDA → validation → models →
                         ensemble → ablations → error analysis → test evaluation → generation
run_all.sh               one command that regenerates every result, figure, the notebook and the report
requirements.txt
src/
  config.py              paths, constants, class list, test-like position range
  data.py                CSV loading, padded per-sequence arrays, grouped folds, test-like masks
  features.py            ~350 causal history features (feature groups used in ablations)
  ngram.py               smoothed n-gram / Markov models
  seqmodels.py           GRU, causal Transformer (ALiBi), TCN — shared step encoder
  train_seq.py           training loop for the networks (AdamW, one-cycle, teacher forcing)
  run_baselines.py       uniform / prior / transition table / n-grams / template LR (5-fold OOF + test)
  run_tabular.py         LightGBM on engineered features (5-fold OOF + test)
  run_seq.py             5-fold training of a network (OOF + test, fold models saved to artifacts/)
  ensemble.py            nested-CV weighted geometric blend + temperature
  ablations.py           one-factor ablations on the development fold
  dev_experiments.py     re-runs the development-fold tuning experiments
  generate.py            event/time generator, multi-step rollouts and sequence diagnostics
  analysis.py            error analysis, calibration, bootstrap CIs
  figures.py             every figure in the notebook / report
results/
  experiment_log.csv     every 5-fold run and ensemble (CV + test log loss)
  dev_experiments.jsonl  development-fold tuning record
  ablations.jsonl        controlled ablations
  generation_diagnostics.json
  preds/*_test.npy       test-set probabilities of every model (OOF files are regenerated, not committed)
  final_test_predictions.csv
  figures/
```

## Reproducing

1. Put `eventflow_train.csv`, `eventflow_test.csv` and `eventflow_test_labels.csv` in `data/`.
2. Install the dependencies: `pip install -r requirements.txt` (Python ≥ 3.10).
3. Run everything:

   ```bash
   bash run_all.sh
   ```

   This takes about 4–5 h on an Apple M4 Max. The networks use MPS, CUDA or CPU automatically.

**About the notebook.** `EventFlow.ipynb` is committed with all outputs, so it can be read without running anything. Re-running it with `RETRAIN = False` (the default) reads cached out-of-fold predictions from `results/preds/*_oof.npy`. Those files are about 600 MB, so they are **not in git**: on a fresh clone, run `bash run_all.sh` once first (or set `RETRAIN = True`). The small per-model test predictions (`results/preds/*_test.npy`) and `results/final_test_predictions.csv` are committed.

Individual steps, for example:

```bash
python -m src.run_seq --model gru --epochs 30          # one model, 5 folds
python -m src.run_seq --model gru --folds 0 --epochs 25  # dev-fold experiment
python -m src.ensemble --models gru transformer tcn lgbm
```

## Protocol in one paragraph

* **Splits.** Folds are grouped by `sequence_id` (5 folds). Every position whose prefix length is in [90, 220] is scored, which mirrors the test task.
* **Leakage control.** All fitted preprocessing (scalers, count tables, gap bins, blend weights) uses only the training folds. Features and networks are strictly causal.
* **Tuning.** Model development and tuning used fold 0. Final models were then trained on all 5 folds with fixed epoch budgets, giving out-of-fold predictions. Blend weights are nested-cross-validated.
* **Test predictions.** These average the 5 fold models. The provided test labels were only used for the final evaluation.

## Notes

* No pretrained weights or external data are used. Every parameter is learned from `eventflow_train.csv`.
* Seeds are fixed (`RANDOM_STATE = 2210`). Small run-to-run differences can still occur on GPU/MPS backends.
* `run_all.sh` reproduces every final result: 5-fold scores, test predictions, ensemble, ablations and generation. The development-fold tuning record (`results/dev_experiments.jsonl`) came from exploratory runs. `python -m src.dev_experiments` re-runs those configurations, but expect agreement to within about ±0.002, not to the last digit.
