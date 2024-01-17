import yaml, json
import datetime as dt
from pathlib import Path


class Config:
    def __init__(self):
        cfg = load_yaml_file("config.yaml")

        # DATA
        self.data_version = cfg["data_version"]
        self.data_dir = get_root_dir() / self.data_version
        self.data_files = [self.data_version + "/" + f for f in cfg["data_files"]]

        # FEATURES & TARGETS
        self.feature_set_size = cfg["feature_set_size"]
        with open(self.data_dir / "features.json") as feature_file:
            feature_metadata = json.load(feature_file)
        self.features = list(feature_metadata["feature_sets"][self.feature_set_size])
        self.target_names = list(cfg["target_weights"].keys())
        self.targets = [f"target_{name}_v4_20" for name in self.target_names]
        self.target_weights = list(cfg["target_weights"].values())

        # PARAMETERS
        self.era_bins = max(2, round(len(self.features) / 200))
        self.specification = f"{self.feature_set_size}_{self.era_bins}bins"
        self.base_params = cfg["base_params"]
        self.tuning_params = load_yaml_file("tuning.yaml")
        self.tuning_base_params = self.tuning_params["base_params"]

        # OUTPUTS
        self.models_dir = get_root_dir() / "models"
        self.base_dir = self.models_dir / f"base/{self.specification}"
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir = get_root_dir() / "results"
        self.eval_file_path = self.results_dir / "evaluation.csv"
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
