import yaml
import datetime as dt
from pathlib import Path


class Config:
    def __init__(self):
        cfg = load_yaml_file("config.yaml")

        # DATA
        self.data_version = cfg["data_version"]
        self.data_dir = get_root_dir() / self.data_version
        self.data_files = [self.data_version + "/" + f for f in cfg["data_files"]]

        # PARAMETERS
        self.features = cfg["features"]
        self.era_bins = int(cfg["era_bins"])
        self.specification = f"{self.features}_{self.era_bins}bins"
        self.base_params = cfg["base_params"]
        self.meta_params = cfg["meta_params"]
        self.tuning_params = load_yaml_file("tuning.yaml")
        self.tuning_base_params = self.tuning_params["base_params"]
        self.tuning_meta_params = self.tuning_params["meta_params"]

        # OUTPUTS
        self.models_dir = get_root_dir() / "models"
        self.base_dir = self.models_dir / f"base/{self.specification}"
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.meta_dir = self.models_dir / f"meta/{self.specification}"
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir = get_root_dir() / "results"
        self.eval_file_path = self.results_dir / "evaluation.csv"
        self.pred_eval_file_path = self.results_dir / "prediction_evaluation.csv"
        self.prod_dir = (
            self.models_dir
            / "prod"
            / "".join(str(dt.datetime.today().date()).split("-"))
        )


def load_yaml_file(file_name: str) -> dict:
    path = Path(__file__).parent.parent.parent / file_name
    content = yaml.safe_load(open(path, "r"))
    return content


def get_root_dir():
    return Path(__file__).parent.parent.parent
