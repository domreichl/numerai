### Next Steps
0. fix evaluate.py:
    - load y_test again for era, numerai_meta_model, etc.
    - enable multi-target results
    - plot cumsum over eras
    - analyze small_2bins vs. small_4bins vs. small_6bins
        - if small_2bins > small_4bins & small_6bins  --> keep setting era_bins in config.py with formula
        - otherwise --> set era_bins in config.yaml to best int and load in config.py as before
1. feature_sets x targets:
    - feature sets:
        [x] small (42)
        [ ] medium (705)
        [ ] 8 feature groups (1226, 35-290 per group)
        [x] ignore 'all' feature for now (crashes my laptop)
    - targets = {cyrus, 20targets}
    - total runs: 1xsmall@20targets, 1xmedium@20targets, 8xfeatureGroup@20targets
    - evaluate/plot:
        - base models
        - different first-order ensembles (within each run; e.g., cyrus vs. 20targets)
        - different second-order ensembles (over all runs/first-order ensembles with implicit weighting)
2. new ensembles:
    - evaluate.py:
        - load y_test again for era, numerai_meta_model, etc.

    - update plot_evaluation.py
    - update prod_predict.py: integration of target_weights
3. check "impute_missing":
    - perform adversarial_validation on missing vs. non-missing
    - if ROC-AUC=0.5 -> keep imputing
4. further ideas:
    - add *_benchmark_models.parquet as features (warning: this will likely decrease MMC)
    - cluster analyses of features & targets (also don't forget feature_stats)
    - numerai_corr as loss for LGB/XGB/StackingNet (see book pp.136-139)            
    - feature neutralization
        - goal: reduce the risk of feature exposures
        - "feature exposure" = a measure of a model's exposure to the risk of individual features, given by the Pearson correlation between a model's predictions and each feature
        - background: the relationship between features and returns is non-stationary (they can have strong predictive power in some eras but not others, or may completely reverse over time); this uncertainty is called "feature risk"
        - method: neutralize a feature by removing the component of your predictions (or "signal") that is correlated with that feature, leaving only the residual unique component of the signal
        - parameters
            - neutralization proportion per feature: 1.0 is too much, but the best proportion varies by feature
            - number of features neutralized: some features might better not be neutralized