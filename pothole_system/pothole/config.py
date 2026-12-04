"""config.toml 읽기. 모든 모듈은 여기서 설정과 경로를 가져간다."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.toml"
DATA_DIR = ROOT / "data"
TEAM_DIR = ROOT / "team"


def load(path: Path = CONFIG_PATH) -> dict:
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    for key in ("path", "pipeline_dir"):
        cfg["model"].setdefault("pipeline_dir", "team")
        p = Path(cfg["model"][key])
        cfg["model"][key] = str(p if p.is_absolute() else (ROOT / p).resolve())
    return cfg
