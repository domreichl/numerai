from utils.config import Config
from utils.data import download_data, save_latest_eras


cfg = Config()
download_data(cfg.data_files)
# save_latest_eras(cfg.data_dir)
