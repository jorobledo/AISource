# Benchmark notebook

`notebooks/benchmark.ipynb` loads the MCPL datasets from ERDA, plots one of
them, trains every model in `model_classes` on every dataset, and plots the
metrics of the generated neutrons as a models x metrics grid. The work is done
by `load_mcpl`, `plot_mcpl_correlations`, `train_models`, `evaluate_models` and
`plot_metrics` in `aisource.benchmark`.
