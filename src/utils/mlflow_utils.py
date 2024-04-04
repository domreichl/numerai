import mlflow

from utils.config import Config


def get_or_create_experiment(experiment_name: str) -> str:
    if experiment := mlflow.get_experiment_by_name(experiment_name):
        return experiment.experiment_id
    else:
        return mlflow.create_experiment(experiment_name)


def get_tags(cfg: Config, additional_tags: dict = {}):
    return {
        "data_version": cfg.data_version,
        "main_target": cfg.main_target,
        "feature_set": cfg.feature_set,
        "skip_n_eras": cfg.skip_n_eras,
        # "era_bins": cfg.era_bins,
        # "selected_bins_idx": cfg.selected_bins_str,
        **additional_tags,
    }
