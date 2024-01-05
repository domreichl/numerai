### Next Steps
0. validation strategy:
    - [x] adversarial validation: first 40% eras vs. last 40% eras -> ROC-AUC = 0.79 -> the time component between eras is not negibible!
    - [x] phase 1: tune 8 base models (boosters) [train/test per bin] --> tune_base.py
    - [x] phase 2: train 10 base models (boosters) with final hparams [full bin data without train-test-split] --> fit_predict_base.py
    - [ ] phase 3a: tune stacking model (DNN) [train/test per bin with x = base model predictions] --> tune_meta.py
    - [ ] phase 3b: fine-tune stacking model (DNN) on 9th bin (CORR & MMC)
    - [ ] phase 4: train stacking model (DNN) with final hparams on 9 bins
    - [ ] phase 5: evaluation on 10th bin (CORR & MMC): avg&max over 9 boosters vs. stacking model vs. predict.pkl vs. validation_benchmark_models.parquet
    - [ ] phase 6: train stacking model (DNN) with final hparams on 10 bins/boosters -> live predictions
-- CURRENT PROBLEM: base models predict all around 0.5 -> meta model doesn't learn (no loss decrease) -> final predictions all the same: 0.4999217 -> stddev(pred)=0 -> error with CORR metric
    --> check predictions of predict.pkl --> are they more variable --> if so, why aren't my base model predictions???
1. code base with a first model, metric, and predictions
    - fix in 'load_data': df = np.array_split(df, era_bins) --> don't split across 'id', but across 'era'
2. numerai_corr as loss for StackingNet
2. extend & generalize code base
3. proper train/val/test data splits