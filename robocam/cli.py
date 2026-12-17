"""스크립트 공통 인자와 실행 결과 폴더."""
from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path

from .config import ROOT, load_config


def base_parser(desc: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--config", action="append", default=[], help="추가 설정 YAML (여러 번 가능)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="설정 덮어쓰기, 예: --set camera.width=1280")
    ap.add_argument("--source", choices=["camera", "video", "synthetic"], help="source.kind 단축")
    ap.add_argument("--video", help="영상 파일 경로 (--source video 자동)")
    ap.add_argument("--mode", choices=["realtime", "step"], help="영상·합성 소스 재생 모드")
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap


def config_from_args(args):
    sets = list(args.set)
    if args.video:
        sets += ["source.kind=video", f"source.video.path={args.video}"]
    if args.source:
        sets.append(f"source.kind={args.source}")
    if args.mode:
        sets.append(f"source.video.mode={args.mode}")
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname).1s %(name)s: %(message)s")
    return load_config(args.config, sets)


def run_dir(cfg, tag: str) -> Path:
    d = ROOT / cfg.latency.dump_dir / f"{datetime.now():%Y%m%d_%H%M%S}_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    return d
