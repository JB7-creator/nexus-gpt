import yaml
from pathlib import Path


def load_config(config_path="configs/model_config.yaml"):
    path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {path}"
        )

    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def display_config(config):
    for section in ["model", "training", "compute"]:
        print(f"\n{section.upper()}")
        print("-" * 20)

        for key, value in config[section].items():
            print(f"{key}: {value}")