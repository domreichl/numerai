### Next Steps
1. optimum LGB+CB ensemble
    [ ] retune target ensembling: ablation of models trained on all 20 targets

### Models & Ensembles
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