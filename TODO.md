### Next Steps
1. validation strategy:
    - [x] adversarial validation: first 40% eras vs. last 40% eras -> ROC-AUC = 0.79 -> the time component between eras is not negibible!
    - [x] phase 1: tune base models
    - [x] phase 2: fit_predict base models for era_bins = {4, 6, 8, 10}
    - [x] phase 3a: evaluate RankEnsemble for 4 base model sets -> best bins: 6 & 8
    - [x] phase 3b: plot performance over era_bins and bins for each base model --> evaluate RankEnsemble after dropping the worst 1-4 bins based on tuning CORR
    - [ ] phase 4: tune StackingNet on train set predictions of base models of bins 6 & 8
    - [ ] phase 5: train StackingNet
    - [ ] phase 6: test set performance evaluation: avg over base models vs. RankEnsembles vs. stacking model (on base models' new predictions) vs. predict.pkl vs. validation_benchmark_models.parquet
    - [ ] phase 7: train everything on 'full' set -> analyze predictions -> live predictions
2. publish BaseEnsemble & MetaEnsemble
3. refactor, extend, and generalize the project code
    - add "base_params" and "meta_params" as json cells into evaluation.csv
    - build full pipeline in Kaggle notebook: get/update data > ... > export pkl model > compare pkl model predictions to live predictions > upload model on Numer.ai > stake 1 NMR
    - build full pipeline with DVC? (add pyproject version to config/param)
4. ideas:
    - numerai_corr as loss for LGB/XGB/StackingNet (see book pp.136-139)
    - understand the evaluation metrics properly & in detail!!
    - ensembling:
        - per bin
        - per feature group
        - per target
        - (a) with pandas .rank(pct=True).mean(axis=1); (b) with DNN (perhaps in combination with (a)?)
    - use feature-neutralized predictions for StackingNet training (add feature neutralization at the end of process_predictions)
    - use 'all' features -> train first-order models per feature group --> train second-order model over first-order model predictions
    - cluster analysis of features and target (for stratification & more ensembling options)
    - add benchmark model predictions as features? (can they be used automatically for live submissions?)
    - make data even coarser
        - feature value bins {0, 1&2&3, 4}
        - target value bins {0, 0.25&0.5&0.75, 1}