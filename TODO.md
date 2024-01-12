### Next Steps
1. refactor, extend, and generalize the project code
    - add "base_params" and "meta_params" as json cells into evaluation.csv
2. additional ensembling over different targets
3. ideas:
    - numerai_corr as loss for LGB/XGB/StackingNet (see book pp.136-139)
    - understand the evaluation metrics properly & in detail!!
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