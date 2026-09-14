"""pytest 전역 설정.

프로젝트 루트를 ``sys.path``에 추가하여 ``config``, ``src`` 패키지 임포트를 보장한다.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
