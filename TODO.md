### Next Steps
1. Autoencoder Experiments:
    [ ] autoencoder_fit.py
        [x] deep, ls 32
        [x] deep, ls 64
        [ ] deep, ls 128
        [ ] deep, ls 256
        [ ] deep, ls 512
    [ ] autoencoder_predict.py
        [x] shallow all
        [x] deep, ls 32 & 64
        [ ] deep, ls 128, 256, 512
    [ ] autoencoder_eval.py
        [x] shallow
        [ ] deep
    [ ] analyze evaluation results
    [ ] analyze latent spaces
    [ ] based models trained on latent spaces
        [ ] features
            [ ] raw encodings
            [ ] scaled encodings
            [ ] binned encodings
            [ ] binned encodings + small
        [ ] hyperparameter tuning
        [ ] fit & predict base models
        [ ] evaluate base ensembles (goal: corr_sharpe>0.8, mmc_sharpe>0.5)
    [ ] optimize autoencoders by tuning batch_size & epochs (epochs only if 100 is often reached)
2. generate final autoencoded features for all eras
3. build+evaluate real ensembles based on autoencoded features
4. build+release prod model based on autoencoded features

### Next
1. train & test my best model on the feature set from the forum
    - https://forum.numer.ai/t/shatteredxs-improved-compact-feature-set-225-features-for-v4-3-midnight-data/6982/8

### Further Ideas
1. experiment with the 8 feature groups (1226 features, 35-290 per group) 
2. add *_benchmark_models.parquet as features (warning: this will likely decrease MMC)
3. cluster analyses of features & targets (also don't forget feature_stats)
4. numerai_corr as loss for LGB/XGB/StackingNet (see book pp.136-139)            
5. feature neutralization
    - goal: reduce the risk of feature exposures
    - "feature exposure" = a measure of a model's exposure to the risk of individual features, given by the Pearson correlation between a model's predictions and each feature
    - background: the relationship between features and returns is non-stationary (they can have strong predictive power in some eras but not others, or may completely reverse over time); this uncertainty is called "feature risk"
    - method: neutralize a feature by removing the component of your predictions (or "signal") that is correlated with that feature, leaving only the residual unique component of the signal
    - parameters
        - neutralization proportion per feature: 1.0 is too much, but the best proportion varies by feature
        - number of features neutralized: some features might better not be neutralized