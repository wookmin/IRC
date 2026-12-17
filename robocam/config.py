"""설정 로딩.

기본 YAML 위에 추가 YAML 과 --set 덮어쓰기를 순서대로 병합한다.
결과는 점 표기 접근이 되는 Config 객체(dict 하위 클래스)다.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config" / "default.yaml"


class Config(dict):
    """cfg.camera.width 처럼 접근할 수 있는 dict. 없는 키는 KeyError 가 아니라 AttributeError."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def get_path(self, dotted: str, default: Any = None) -> Any:
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def to_dict(self) -> dict:
        return _plain(self)


_RESERVED = set(dir(dict)) | {"get_path", "to_dict"}


def _wrap(obj: Any, path: str = "") -> Any:
    if isinstance(obj, dict):
        bad = [k for k in obj if k in _RESERVED]
        if bad:
            # cfg.update 처럼 dict 메서드와 이름이 겹치면 점 표기 접근이 메서드를 돌려줘 조용히 틀린다
            raise ValueError(f"설정 키가 dict 메서드 이름과 겹칩니다: {[path + k for k in bad]}")
        return Config({k: _wrap(v, f"{path}{k}.") for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(v, path) for v in obj]
    return obj


def _plain(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_plain(v) for v in obj]
    return obj


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def parse_override(item: str) -> tuple[list[str], Any]:
    """'camera.width=1280' → (['camera','width'], 1280). 값은 YAML 문법으로 해석한다."""
    if "=" not in item:
        raise ValueError(f"--set 형식은 key.sub=value 여야 합니다: {item!r}")
    key, raw = item.split("=", 1)
    return key.strip().split("."), yaml.safe_load(raw)


def load_config(paths: Iterable[str | Path] = (), overrides: Iterable[str] = (),
                base: str | Path = DEFAULT_CONFIG) -> Config:
    with open(base, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            data = deep_merge(data, yaml.safe_load(f) or {})
    for item in overrides:
        keys, value = parse_override(item)
        node = data
        for k in keys[:-1]:
            if k not in node or not isinstance(node[k], dict):
                raise KeyError(f"설정에 없는 경로: {'.'.join(keys)}")
            node = node[k]
        if keys[-1] not in node:
            raise KeyError(f"설정에 없는 키: {'.'.join(keys)} (오타 방지를 위해 새 키 추가는 막음)")
        node[keys[-1]] = value
    return _wrap(data)
