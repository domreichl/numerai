from numerapi import NumerAPI

from utils.config import Config


cfg = Config()
napi = NumerAPI()

for file in cfg.data_files:
    napi.download_dataset(file)
