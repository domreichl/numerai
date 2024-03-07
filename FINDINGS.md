## Findings
1. Adversarial Validation along Time Dimension:
    - see adversarial_validation.ipynb
    - Method: training a binary RandomForestClassifier on class 0 = first 40% of eras and class 1 = last 40% of eras
    - Result: ROC-AUC = 0.791
    - Conclusion: significant distributional drift in features over time; therefore, split data into bin_eras and ensemble the base models trained on each bin
2. Adversarial Validation of Missing Target Values:
    - see missing_values.ipynb
    - Method: training a binary RandomForestClassifier on class 0 = target value missing and class 1 = target available
    - Results:
        - ROC-AUC for 3 targets with missing values: jerome=0.69, ben=0.79, jeremy=0.8
        - For comparison of NaNs vs. specific target values [0.0, 0.25, 0.5, 0.75, 1.0], the ROC-AUC is even higher (0.81-0.92)
    - Conclusions:
        - Significant difference in features for available vs. missing target values
        - No significant difference in adversarial results between features for NaNs and those for a specific target value (i.e., NaN features are a category of their own)
    - Futher considerations:
        - Target value = 0.5 in 50% of cases
        - Target value = NaN in 0.5% of cases -> negligible -> just use the mode for imputation
3. Number of era_bins:
    - The optimal number of era_bins is 6 (see results/evaluation_era_bins).
    - This finding has been replicated when testing with increased n_estimators & subselecting bins-specific models: 6 remains optimal.
    - New finding (2024/02/28): ensembling only the models for era_bins idx 2-5 (while dropping idx 0+1) significantly increases performance compared to keeping all and compared to alternative model subsets (ensemble compilations).
4. Features:
    - see find_top_target.ipynb
    - Training on 'medium' is significantly better than on 'small'.
    - Ensembling on 'medium' alone is better than on an ensemble of 'medium' and 'small' combined.
    - Feature set 'shatteredx' significantly outperforms 'medium' features.
5. Targets:
    - see find_top_target.ipynb
    - The best target ensemble combines 4 top targets (cyrus, xerxes, caroline, and echo).
    - Actually, dropping the main target (cyrus) as well and keeping only 3 (xerxes, caroline, and echo) would produce even better results.
6. Ensembling Order:
    - Is it better to (a) ensemble everything at once (super-ensemble) or (b) first over eras, then over targets or (c) first over targets, then over eras?
    - The difference is very small, but the raking of ordering methods is: (c) > (a) > (b), so ensemble over targets first.
    - Averaging without ranking at the first ensembling step slightly decreases performance scores.
7. Autoencoder:
    - When comparing 1 vs. 3 hidden layers (shallow vs. deep) and a latent space size of {32, 64, 128, 256, 512}
        - The lowest training & validation MSE is achieved by a shallow network with latent space size 512, trained with batch size 256.
        - The highest CORR & MMC of subsequent booster models is achieved by a deep network with latent space size 128, trained with batch size 512.
    - The best way to process autoencodings is binning percentage ranks (significantly better than raw encodings or percentage ranks directly).
        - How to rank before binning: Ranking features over all rows is better (for the best-performing model) than over rows grouped by era.
    - Training with 'relu' for latent space activation was default; with 'tanh' or 'sigmoid', the loss failed to decrease during training.
    - Performance:
        - When ensembling lgb models trained on autoencoded features, a simple ensemble over era bins outperforms all target ensembles.
        - CORR is lower for ensembles based on autoencoded features, but MMC significantly higher.
    - Release: It's important to only use the encoder model (keras.Sequential) and not the whole custom class (Autoencoder) for pickling and uploading to Numerai.
    - Addendum:
        - The "deepest" architecture with 2 additional hidden layer performs significantly worse than any "deep" model.
        - Using features "small_medium_shattered" (the union of feature sets "small", "medium", and "shatteredx") produces worse results than training on "all" features.
8. Hyperparameters:
    - Increasing n_estimators from 500 to 2000 to 5000 significantly improves base model performance, but 10k is worse than 5k.
9. Ensembles of Algorithms:
    - see analyze_performance_algoensembles.ipynb
    - Ensembling LightGBM+CatBoost slightly outperforms LightGBM alone and significantly outperforms all other combinations of algorithms.
    - The order of ensembling doesn't seem to matter much: continue testing, but perhaps just stick to the "all_at_once" ensembling method in the end.
    - In these tests, target ensembling mattered: top4_targets > top3_targets > main_target.