### Next Steps
1. target ensemble
    - with "manual" weights: duplicating prediction columns N-M times for important targets
        - M for the main target (cyrus)
        - N+ for those targets mentioned in articles & tutorials (teager, jerome, etc.)
2. refactor, extend, and generalize the project code
    - add "base_params" and "meta_params" as json cells into dataframe for evaluation.csv
3. read all bookmarked webpages
4. ideas:
    - numerai_corr as loss for LGB/XGB/StackingNet (see book pp.136-139)
    - understand the evaluation metrics properly & in detail!!
    - live_benchmark_models.parquet can be incorporated into uploaded models
        - v4.3 introduced support for passing in live_benchmark_models to the predict function
        - this means, I can use benchmark predictions (train & validation) as additional features
    - ensembling:
        - per bin
        - per feature group
        - per target
        - (a) with pandas .rank(pct=True).mean(axis=1); (b) with DNN (perhaps in combination with (a)?)
    - use feature-neutralized predictions for StackingNet training (add feature neutralization at the end of process_predictions)
    - cluster analyses of features & targets
    - use 'all' features -> train first-order models per feature group --> train second-order model over first-order model predictions
    - cluster analysis of features and target (for stratification & more ensembling options)
    - add benchmark model predictions as features? (can they be used automatically for live submissions?)
    - make data even coarser
        - feature value bins {0, 1&2&3, 4}
        - target value bins {0, 0.25&0.5&0.75, 1}