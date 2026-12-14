import yaml
from pathlib import path

def load_config(config_path="configs/model_config.yaml"):
    path=path(config_path)

    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        config=yaml.safe_load(file)

        return config

        def display_config(config):
            print("\nMODEL")
            print("____")

            print("\nMODEL")

            for key,value in config["model"].items():
                print(f"{key}: {value}")


                print("\nTRAINING")
                for key, value in config["training"].items():
                    print(f"{key}: {value}")


                    print("\nCOMPUTE")
                    for key,value in config["compute"].items():
                        print(f"{key}: {value}")