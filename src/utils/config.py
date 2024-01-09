import yaml
from pathlib import Path


class Config:
    def __init__(self):
        cfg = load_yaml_file("config.yaml")
        self.data_version = cfg["data_version"]
        self.data_dir = get_root_dir() / self.data_version
        self.data_files = [self.data_version + "/" + f for f in cfg["data_files"]]
        self.results_dir = get_root_dir() / "results"
        self.eval_file_path = self.results_dir / "evaluation.csv"
        self.features = cfg["features"]
        self.era_bins = int(cfg["era_bins"])
        self.base_params = cfg["base_params"]
        self.meta_params = cfg["meta_params"]
        self.tuning_params = load_yaml_file("tuning.yaml")
        self.tuning_base_params = self.tuning_params["base_params"]
        self.tuning_meta_params = self.tuning_params["meta_params"]


def load_yaml_file(file_name: str) -> dict:
    path = Path(__file__).parent.parent.parent / file_name
    content = yaml.safe_load(open(path, "r"))
    return content


def get_root_dir():
    return Path(__file__).parent.parent.parent
