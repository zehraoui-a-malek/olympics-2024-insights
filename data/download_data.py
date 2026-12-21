import kagglehub
import shutil
from pathlib import Path

# Download latest version
download_path = kagglehub.dataset_download("piterfm/paris-2024-olympic-summer-games")

raw_dir = Path(__file__).resolve().parent / "raw"
raw_dir.mkdir(parents=True, exist_ok=True)
shutil.copytree(download_path, raw_dir, dirs_exist_ok=True)

print("Dataset files saved to:", raw_dir)