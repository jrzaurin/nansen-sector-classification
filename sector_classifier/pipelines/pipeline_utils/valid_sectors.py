from pathlib import Path

import yaml


def load_valid_sectors(yaml_path: Path) -> list[str]:

    with open(yaml_path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return sorted(raw.keys())
