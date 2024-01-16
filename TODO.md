### Next Steps
1. target ensemble:
    - with "manual" weights: duplicating prediction columns N-M times for important targets
        - M for the main target (target_cyrus_v4_20)
        - N+ for prominent targets (teager, jerome, ralph)
    - each target represents a type of stock market return
        - eg. residual to market/country/sector vs market/country/style
        - over a time horizon (e.g., 20 or 60 market days)
    - auxiliary targets may contain NaNs
2. additional features:
    - 'all' & 8 feature_groups
    - *_benchmark_models.parquet
3. further ideas:
    - cluster analyses of features & targets
    - numerai_corr as loss for LGB/XGB/StackingNet (see book pp.136-139)            
    - feature neutralization
        - goal: reduce the risk of feature exposures
        - "feature exposure" = a measure of a model's exposure to the risk of individual features, given by the Pearson correlation between a model's predictions and each feature
        - background: the relationship between features and returns is non-stationary (they can have strong predictive power in some eras but not others, or may completely reverse over time); this uncertainty is called "feature risk"
        - method: neutralize a feature by removing the component of your predictions (or "signal") that is correlated with that feature, leaving only the residual unique component of the signal
        - parameters
            - neutralization proportion per feature: 1.0 is too much, but the best proportion varies by feature
            - number of features neutralized: some features might better not be neutralized