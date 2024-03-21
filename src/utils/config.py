import csv, yaml, json
import datetime as dt
from pathlib import Path


class Config:
    def __init__(self, feature_set=None):
        cfg = load_yaml_file("config.yaml")

        # DATA
        self.data_version = cfg["data_version"]
        self.data_dir = get_root_dir() / self.data_version
        self.data_files = [self.data_version + "/" + f for f in cfg["data_files"]]

        # FEATURES & TARGETS
        if feature_set:
            self.feature_set = feature_set
        else:
            self.feature_set = cfg["feature_set"]
        if self.feature_set in ["small", "medium", "all"]:
            with open(self.data_dir / "features.json") as feature_file:
                feature_metadata = json.load(feature_file)
                self.features = list(feature_metadata["feature_sets"][self.feature_set])
        else:
            with open(
                self.data_dir / f"features_{self.feature_set}.csv"
            ) as feature_file:
                self.features = [row[0] for row in csv.reader(feature_file)]
        self.target_names = cfg["targets"]
        self.targets = [f"target_{name}_v4_20" for name in self.target_names]

        # PARAMETERS
        self.era_bins = cfg["era_bins"]
        self.selected_bins_idx = cfg["selected_bins_idx"]
        self.algorithm = cfg["algorithm"]
        self.base_params = cfg["base_params"][self.algorithm]
        self.tuning_params = load_yaml_file("tuning.yaml")
        self.tuning_base_params = self.tuning_params["base_params"]

        # OUTPUTS
        self.models_dir = get_root_dir() / "models"
        self.base_dir = self.models_dir / f"base/{self.feature_set}"
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir = get_root_dir() / "results"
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
