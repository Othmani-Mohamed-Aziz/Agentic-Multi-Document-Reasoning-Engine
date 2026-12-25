from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def load_config(path: str | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Allow env-var overrides for sensitive fields
    if os.getenv("OLLAMA_BASE_URL"):
        cfg["llm"]["base_url"] = os.getenv("OLLAMA_BASE_URL")
    return cfg


def get(section: str, key: str, default: Any = None) -> Any:
    return load_config().get(section, {}).get(key, default)
