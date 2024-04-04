import csv, yaml, json
import datetime as dt
from pathlib import Path


class Config:
    def __init__(
        self,
        file_name: str = "config.yaml",
        skip_n_eras: int = None,
        feature_set: str = None,
    ):
        self.root_dir = Path(__file__).parent.parent.parent
        with open(self.root_dir / file_name, "r") as file:
            cfg = yaml.safe_load(file)

        # DATA
        self.data_version = cfg["data_version"]
        self.main_target = cfg["main_target"]
        self.data_dir = self.root_dir / self.data_version
        self.data_files = [self.data_version + "/" + f for f in cfg["data_files"]]

        # FEATURES
        with open(self.data_dir / "features.json") as feature_file:
            feature_metadata = json.load(feature_file)
        self.feature_set = feature_set if feature_set else cfg["feature_set"]
        if self.feature_set in ["small", "medium", "all"]:
            self.features = list(feature_metadata["feature_sets"][self.feature_set])
        elif self.feature_set == "autoenc":
            self.features = []
        else:
            with open(
                self.data_dir / f"features_{self.feature_set}.csv"
            ) as feature_file:
                self.features = [row[0] for row in csv.reader(feature_file)]

        # TARGETS
        self.all_targets = feature_metadata["targets"]
        self.all_target_names = [
            t.split("_")[1] for t in self.all_targets if t.endswith("_20")
        ]
        self.target_ensemble = cfg["target_ensemble"]
        self.targets = [f"target_{name}_v4_20" for name in self.target_ensemble]

        # PARAMETERS
        self.skip_n_eras = skip_n_eras if skip_n_eras else cfg["skip_n_eras"]
        self.model_type = cfg["model_type"]
        self.hparams = cfg["hparams"][self.model_type]

        # OUTPUTS
        # TODO: update
        self.models_dir = self.root_dir / "models"
        self.base_dir = self.models_dir / f"base/{self.feature_set}"
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir = self.root_dir / "results"
        self.prod_dir = (
            self.models_dir
            / "prod"
            / "".join(str(dt.datetime.today().date()).split("-"))
        )
