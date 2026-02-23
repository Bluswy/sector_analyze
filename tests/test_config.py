from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from app.config import load_config, mask_secret


def _read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _write_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def _base_files(tmp_path: Path) -> Path:
    root = Path(__file__).resolve().parents[1]
    cfg_dir = tmp_path / "config"
    example = _read_yaml(root / "config" / "config.example.yaml")
    local = _read_yaml(root / "config" / "config.local.yaml")
    _write_yaml(cfg_dir / "config.example.yaml", example)
    _write_yaml(cfg_dir / "config.local.yaml", local)
    return cfg_dir


def test_missing_local_config_raises(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True)
    example = _read_yaml(root / "config" / "config.example.yaml")
    _write_yaml(cfg_dir / "config.example.yaml", example)

    with pytest.raises(FileNotFoundError):
        load_config(cfg_dir)


def test_invalid_sector_weight_sum_raises(tmp_path: Path) -> None:
    cfg_dir = _base_files(tmp_path)
    example = _read_yaml(cfg_dir / "config.example.yaml")
    bad = deepcopy(example)
    bad["strategy"]["sector_score"]["weights"]["f1"] = 0.30
    _write_yaml(cfg_dir / "config.example.yaml", bad)

    with pytest.raises(ValueError):
        load_config(cfg_dir)


def test_invalid_stock_component_weight_sum_raises(tmp_path: Path) -> None:
    cfg_dir = _base_files(tmp_path)
    example = _read_yaml(cfg_dir / "config.example.yaml")
    bad = deepcopy(example)
    bad["strategy"]["stock_factor_components"]["s2"]["turnover_rate_weight"] = 0.50
    _write_yaml(cfg_dir / "config.example.yaml", bad)

    with pytest.raises(ValueError):
        load_config(cfg_dir)


def test_invalid_v2_hot_weight_sum_raises(tmp_path: Path) -> None:
    cfg_dir = _base_files(tmp_path)
    example = _read_yaml(cfg_dir / "config.example.yaml")
    bad = deepcopy(example)
    bad["strategy"]["v2"]["hot_confirm_weight"] = 0.30
    _write_yaml(cfg_dir / "config.example.yaml", bad)

    with pytest.raises(ValueError):
        load_config(cfg_dir)


def test_mask_secret() -> None:
    assert mask_secret("abcd") == "****"
    assert mask_secret("abcdef") == "ab***ef"
