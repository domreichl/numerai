### Next Steps
[ ] build & release TE5_SKIP (that includes cyrus model -> for comparison between my eval & actual performance)
    [ ] also release TE4_SKIP with SKIP_N_ERAS integrated [as a new model!!]
[ ] refit autoencoders
    [ ] autoencoder_fit.py @train
    [ ] autoencoder_uptrain.py (new script) @full
[ ] reevaluate autoencoder models
    [ ] autoencoder_fit.py @train
    [ ] autoencoder_eval.py
    [ ] autoencoder_predict.py
    [ ] autoencoder_postprocess.py
    [ ] @GPU: autoencoder_lgb.py -> autoenc_base_fit.py @top 10 targets
    [ ] autoenc_base_predict.py
    [ ] evaluate_target_ensembles.py
[ ] rebuild prod autoencoder model
    [ ] autoencoder_fit.py @full
    [ ] autoencoder_eval.py
    [ ] autoencoder_predict.py
    [ ] autoencoder_postprocess.py
    [ ] @GPU: prod train @top 5 targets
    [ ] prod_
    [ ] evaluate_target_ensembles.py
[ ] refactoring
    [ ] major refactoring of all scripts
        - "stage" parameter in config for {"tune", "test", "prod"} to use the right split & specific model folder
        - scripts should only contain the bare minimum function calls and mlflow tracking
            - put all else into utils
            - set even mlflow experiment name automatically using "stage" parameter
    [ ] list all steps in the table
    [ ] integrate with DAGSHUB
    [ ] refactor all scripts
        - use 
            -> then I don't need separate scripts for fitting & predicting with models for tuning, evaluation, and prod (but only the parameter change)
    [ ] pipeline in (a) README or (b) DVC
        - track top 4 (& top 10) targets over time!

### Models & Ensembles
- integration of *_60 targets
- additional ensembling methods:
    - weighted averages (book 314-315)
    - blending ensemble with meta-model (book 318-319)
    - stacking ensemble with meta-leraner (book 323-325)
- Neural networks for tabular competitions (231-234 + 279-280), perhaps using KerasTuner (285-294)
- numerai_corr as loss for LGB/XGB/StackingNet (book 136-139)
- era boosting: https://forum.numer.ai/t/era-boosted-models/189
- era splitting:
    - https://forum.numer.ai/t/era-splitting-re-ignited/7121
    - https://forum.numer.ai/t/era-splitting-invariant-learning-for-gradient-boosted-decision-trees/6690

### Feature Engineering & Selection
- cluster analyses of features & targets (also don't forget feature_stats)
- experiment with the 8 feature groups (1226 features, 35-290 per group)
- feature selection with Boruta/BorutaShap
    - https://github.com/scikit-learn-contrib/boruta_py
    - https://pypi.org/project/BorutaShap/
    - https://medium.com/geekculture/boruta-feature-selection-explained-in-python-7ae8bf4aa1e7
    - https://www.kaggle.com/code/residentmario/automated-feature-selection-with-boruta
- Feature neutralization
    - goal: reduce the risk of feature exposures
    - "feature exposure" = a measure of a model's exposure to the risk of individual features, given by the Pearson correlation between a model's predictions and each feature
    - background: the relationship between features and returns is non-stationary (they can have strong predictive power in some eras but not others, or may completely reverse over time); this uncertainty is called "feature risk"
    - method: neutralize a feature by removing the component of your predictions (or "signal") that is correlated with that feature, leaving only the residual unique component of the signal
    - parameters
        - neutralization proportion per feature: 1.0 is too much, but the best proportion varies by feature
        - number of features neutralized: some features might better not be neutralized

### Numerai
- compare prod performances for all models: rounds 664-668 (prod_performance.csv) vs. era 1099 (latest_eras.parquet)
- reanalyze prod performance on resolved model rounds only (once I have 10+ rounds for all models) -> if wildly different, write forum post on eval vs. prod/live performance