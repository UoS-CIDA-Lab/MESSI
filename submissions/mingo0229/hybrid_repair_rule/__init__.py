"""MESSI 학습용 패키지.

JAX를 불러오기 전에 MESSI가 요구하는 난수 설정을 기본값으로 둔다 (SETUP_LOG.md 3절).
rl-class 환경에는 이미 고정돼 있지만, 다른 파이썬으로 실행해도 바로 돌게 하기 위한 안전장치다.
JAX_PLATFORMS는 건드리지 않는다 (나중에 GPU 서버에서 돌릴 때 CPU로 묶이지 않도록).
"""
from __future__ import annotations

import os

os.environ.setdefault("JAX_THREEFRY_PARTITIONABLE", "0")
