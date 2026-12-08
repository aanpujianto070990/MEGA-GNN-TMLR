# Thesis configurations

Base configs: `AML-Small-{HI,LI}-{Multi,MEGA}-GIN.yaml` (paper model and optimizer
settings including batch_accumulation 4, thesis training protocol: HI at most 20
epochs with early-stopping patience 5, LI at most 40 epochs with patience 8, because
in the pilot both LI baselines were still improving after 20 epochs). The experiment configurations are the base
config plus command-line overrides of `cfg.temporal` (MegaGNN/config/thesis_config.py,
MegaGNN/layer/temporal.py):

| Configuration | Overrides | Backbones | Seeds |
|---|---|---|---|
| baseline | (none) | Multi-GIN | 1-10 |
| + Time2Vec | `temporal.encoding time2vec` | Multi-GIN | 1-5 |
| + fixed sinusoid | `temporal.encoding sinusoid` | Multi-GIN | 1-5 |
| + decay | `temporal.decay True` | Multi-GIN | 1-5 |
| full (Time2Vec + decay) | `temporal.encoding time2vec temporal.decay True` | Multi-GIN | 1-10 |

Example:

```
python -m MegaGNN.main --cfg configs/thesis/AML-Small-LI-Multi-GIN.yaml --gpu 0 \
    seed 3 name_tag full temporal.encoding time2vec temporal.decay True \
    out_dir results dataset.dir data
```

Temporal module, with delta_t = seconds since the sender's previous incoming
transaction (strictly earlier; -1 if none), used in days and limited to a horizon
H = `temporal.horizon_days` (2 days in these configs, decision 2026-10-29):
t = min(delta_t, H), and senders without incoming money in the last H days
(including those without history) get t = H and a recent flag of 0.
- encoding: Time2Vec [w0 t + p0, sin(wi t + pi)], k = `temporal.dim` periodic
  components initialised at periods log-spaced between `temporal.min_period_days`
  and `temporal.max_period_days` (1 hour - 2 days here), plus the recent flag, projected and added to
  the encoded edge features; `sinusoid` keeps the same initial values frozen;
- decay: w = exp(-lambda t) (exp(-lambda H) without recent incoming money), lambda learned from
  `temporal.decay_init`; multiplies each GINE message before the neighbour sum
  (Multi-GIN) or each parallel edge before the parallel-edge sum (MEGA-GIN).

`run_summary.json` records the horizon, the learned lambda and Time2Vec periods.
Runs of the encoding / decay configurations made before the horizon (no
`horizon_days` in `run_summary.json`) are superseded, see `thesis/done_runs.txt`.

Main experiment (supervisor decision 2026-10-21): backbone **Multi-GIN+EU only**,
2 datasets x (10 + 10 + 5 + 5 + 5) = 70 runs; the run list is `thesis/plan.py`.
The MEGA-GIN configs stay in this folder (and the decay path for parallel-edge
aggregation stays in the code), but MEGA-GIN is not part of the main experiment.

## Study 2: MEGA-PNA + preprocessing (2026-11-28)

`AML-Small-{LI,HI}-MEGA-PNA.yaml` keep the model, batch and optimizer settings of
`configs/PNA/` (PNA layers and parallel-edge aggregation, dim 20, lr 0.0008,
batch 8192, CE weight 1:7, no ports) with the thesis training protocol above.
`dataset.preproc` selects the edge features: `orig` (Multi-GNN) or `v2`
(`MegaGNN/datasets/aml_dataset.py:edge_features_v2`: log amount converted to one
currency with rates estimated from the training transactions, cross-currency flag,
time of day, one-hot currency and payment format, normalised with training
statistics only; log-scaled ports), cached in `processed/` or `processed_v2/`.
The run list, phases and decision rules are in `thesis/plan_s2.py`; the notebook
is `Eksperimen_Studi2_Kaggle.ipynb`.

Analysis: `thesis/pack_results_s2.ps1` packs the session folders kept outside
Kaggle (with `meta_Small-LI.csv.gz` from `thesis/metadata.py`) into one zip;
`Analisis_Studi2_Kaggle.ipynb` runs `thesis/analysis.py --study 2 --val-threshold`
on it (CPU): H1 = prep vs orig on active-period F1 of LI-Small (one confirmatory
test), H2 = AP, Recall@0.1% and Recall@0.5% of the active period (Holm-corrected
together), plus an exploratory family, per-seed values and spread across seeds.
