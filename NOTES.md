### Work
- perhaps use Kaggle Notebook with GPU
- 2h per day until 2024/03/31
- at the end of March, decide based on earnings & learnings whether to continue or switch to Kaggle

### Ideas
- IMPORTANT: 'id' is a unique identifier, which doesn't allow historical/time-series tracking of specific stocks
- use 'all' features -> train first-order models per feature group --> train second-order model over first-order model predictions
- more ensembling:
    - over feature groups
    - over multiple targets
    - over model architectures (eg LGBM & DNN)
- cluster analysis of features and target (for stratification & more ensembling options)
- add benchmark model predictions as features? (can they be used automatically for live submissions?)
- custom loss function for LGB/XGB that directly optimizes for CORR/MMC? (see book pp.136-139)
- make data even coarser
    - feature value bins {0, 1&2&3, 4}
    - target value bins {0, 0.25&0.5&0.75, 1}

### Tournament
- task: predict target values 20 days into the future
- every Tue-Sat: release of new live features -> submit new live predictions

### Metrics
- validation metrics (per era)
    - CORR (correlation)
        - a numerai-specific variant of Pearson Correlation between model & target
        - fn: numerai_corr
        - COVV20V2 = CORR with 20-day return target using v2 of the scoring function
    - MMC (meta-model contribution)
        - a measure of how uniquely additive your model is to the Numerai Meta Model
        - fn: correation_contribution
    - plotting validation metrics over eras can be seen as a backtest
- performance metrics (CORR or MMC over all eras)
    - Mean
    - Sharpe = Mean/STD
    - MaxDrawdown = maximum peak to through drop in a cumulative score
    - Delta = abs(MeanFirstHalf - MeanSecondHalf)
- tournament metrics (over 20 days)
    - CORJ60: CORR with target_jerome_v4_60
    - CORR20V2: CORR with target_cyrus_v4_20 (main target)
    - TC: True Contribution to the hedge fund's returns [replaced by MMC on Jan 2024]
    - MMC: Meta Model Contribution [MAIN METRIC]
    - BMC: Benchmark Model Contribution

### Data
- v4.2 (released 2023/09)
    - features.json: feature statistics
    - train_int8.parquet: training data
    - validation_int8.parquet: training+validation data that expands weekly
    - live_int8.parquet: live features for predictions, changes daily
    - live_example_preds.parquet: example prediction file for submission
    - meta_model.parquet: for computing MMC
    - benchmarking sets:
        - live_benchmark_models.parquet
        - validation_benchmark_models.parquet
        - train_benchmark_models.parquet
- id: stock identifier
- era: date, weekly (1 era = 5 days)
- features: quantitative attributes of each stock
    - 3 size groups: small, medium, all
    - 8 feature groups that group techincal signals, analyst ratings, etc.
    - contains: fundamentals (eg P/E ratio), technical signals (eg RSI), market data (eg short interest), secondary data (eg analyst ratings), etc.
    - values 0-4 (5 equal bins, 2 includes missing)
- targets: a measure of returns over the next 20 business days (4 eras)
    - stock-specific returns (eg APPL bullish relative to tech sector trend)
    - values .0, .25, .5, .75, 1. (5 unequal bins)

### Models
- try ExponentialSmoothing, DT, RF, XGB, LGBM, RNN, CNN
- ensembling methods: 1 model per feature, per target, per era
- ensembling weights
    - based on feature group/importance: 1.0 small overall, 0.8 small, 0.6 medium, 0.4 all
    - based on metric/CORR: some factor...
    - based on era: past vs. recent

### Techniques
- Feature Neutralization
    - goal: reduce the risk of feature exposures
    - "feature exposure" = a measure of a model's exposure to the risk of individual features, given by the Pearson correlation between a model's predictions and each feature
    - background: the relationship between features and returns is non-stationary (they can have strong predictive power in some eras but not others, or may completely reverse over time); this uncertainty is called "feature risk"
    - method: neutralize a feature by removing the component of your predictions (or "signal") that is correlated with that feature, leaving only the residual unique component of the signal
    - parameters
        - neutralization proportion per feature: 1.0 is too much, but the best proportion varies by feature
        - number of features neutralized: some features might better not be neutralized
- Target Ensemble
    - in addition to main target, several auxiliary targets -> allows training models on each & ensembling them
    - each target represents a type of stock market return
        - eg. residual to market/country/sector vs market/country/style
        - over a time horizon (e.g., 20 or 60 market days)
    - main target: target_cyrus_v4_20, which most closely matches the type of returns we want for our hedge fund
    - target values: 5 or 7 bins of floats between 0.0 and 1.0 (NaNs may be in auxiliary targets but not in main target)