## Next Steps
0. more autoencoders (deep & deepest) with latent_space_size=128 with small_medium_shatteredx features
    [x] fit
    [x] predict
    [x] eval
    [ ] postprocess
    [ ] lgb

### Feature Engineering & Selection
- cluster analyses of features & targets (also don't forget feature_stats)
- experiment with the 8 feature groups (1226 features, 35-290 per group)
- feature selection with Boruta/BorutaShap
    - https://github.com/scikit-learn-contrib/boruta_py
    - https://pypi.org/project/BorutaShap/
    - https://medium.com/geekculture/boruta-feature-selection-explained-in-python-7ae8bf4aa1e7
    - https://www.kaggle.com/code/residentmario/automated-feature-selection-with-boruta
- feature neutralization
    - goal: reduce the risk of feature exposures
    - "feature exposure" = a measure of a model's exposure to the risk of individual features, given by the Pearson correlation between a model's predictions and each feature
    - background: the relationship between features and returns is non-stationary (they can have strong predictive power in some eras but not others, or may completely reverse over time); this uncertainty is called "feature risk"
    - method: neutralize a feature by removing the component of your predictions (or "signal") that is correlated with that feature, leaving only the residual unique component of the signal
    - parameters
        - neutralization proportion per feature: 1.0 is too much, but the best proportion varies by feature
        - number of features neutralized: some features might better not be neutralized

### Models & Ensembles
- CatBoost: treating features and targets as categorical variables
- ensembling over {LightGBM, XGBoost, HistGradientBoosting, CatBoost}
- additional methods for ensembling base+target ensembles (+ the best ensembles from above):
    - weighted averages (book 314-315)
    - blending ensemble with meta-model (book 318-319)
    - stacking ensemble with meta-leraner (book 323-325)
- Neural networks for tabular competitions (231-234 + 279-280), perhaps using KerasTuner (285-294)
- numerai_corr as loss for LGB/XGB/StackingNet (book 136-139)
- broader tuning of 14 hyperparameters (book 254-255) with TPE approach using Optuna (298-299)

### Numerai
- reanalyze prod performance on resolved model rounds only (once I have 10+ rounds for all models) -> if wildly different, write forum post on eval vs. prod/live performance