### Next Steps
0. retune base models on 'medium' features
    - understand the evaluation metrics properly & in detail!!
    - QUESTION: (why) do base models get worse on every era bin?
1. validation strategy:
    - [x] adversarial validation: first 40% eras vs. last 40% eras -> ROC-AUC = 0.79 -> the time component between eras is not negibible!
    - [x] phase 1: tune 8 base models (boosters) [train/test per bin] --> tune_base.py
    - [x] phase 2: train 10 base models (boosters) with final hparams [full bin data without train-test-split] --> fit_predict_base.py
    - [ ] phase 3a: tune stacking model (DNN) [train/test per bin with x = base model predictions] --> tune_meta.py
    - [ ] phase 3b: fine-tune stacking model (DNN) on 9th bin (CORR & MMC)
    - [ ] phase 4: train stacking model (DNN) with final hparams on 9 bins
    - [ ] phase 5: evaluation on 10th bin (CORR & MMC): avg&max over 9 boosters vs. stacking model vs. predict.pkl vs. validation_benchmark_models.parquet
    - [ ] phase 6: train stacking model (DNN) with final hparams on 10 bins/boosters -> live predictions
--- IDEA: bin base model predicions into [0, 0.25, 0.5, 0.75, 1.]
2. code base with a first model, metric, and predictions
    - fix in 'load_data': df = np.array_split(df, era_bins) --> don't split across 'id', but across 'era'
3. numerai_corr as loss for StackingNet
4. refactor, extend, and generalize the project code
5. refinements:
    - try reducing the number of era_bins