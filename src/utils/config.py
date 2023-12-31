import yaml
from pathlib import Path


class Config:
    def __init__(self, file_name="config.yaml"):
        cfg = load_yaml_file(file_name)
        self.data_version = cfg["data_version"]
        self.data_dir = get_root_dir() / self.data_version
        self.results_dir = get_root_dir() / "results"
        self.data_files = [self.data_version + "/" + f for f in cfg["data_files"]]
        self.feature_set = cfg["feature_set"]


class TuningParameters:
    def __init__(self, file_name="tuning.yaml"):
        params = load_yaml_file(file_name)
        self.replications = int(params["replications"])
        self.hparams = {k: list(v) for k, v in params.items() if k != "replications"}


def load_yaml_file(file_name: str) -> dict:
    path = Path(__file__).parent.parent.parent / file_name
    content = yaml.safe_load(open(path, "r"))
    return content


def get_root_dir():
    return Path(__file__).parent.parent.parent
