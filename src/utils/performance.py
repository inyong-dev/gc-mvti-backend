"""성능 측정 유틸리티.

응답 시간과 메모리 사용량을 측정하는 데코레이터/컨텍스트 매니저를 제공한다.

- 응답 시간: ``time.perf_counter``
- peak 메모리: ``tracemalloc`` (교차 플랫폼, Python 힙 추적)
- RSS(상주 메모리): ``psutil`` (스펙 명시, 미설치 시 0.0 폴백)

요구사항: 응답시간 2초 이내(목표 ~300ms), 메모리 50~100MB.
"""
from __future__ import annotations

import functools
import logging
import time
import tracemalloc
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, TypeVar, cast

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


def get_rss_memory_kb() -> float:
    """현재 프로세스의 RSS(상주 메모리) 사용량을 KB 단위로 반환한다.

    psutil 미설치 환경에서는 0.0을 반환한다.
    """
    try:
        import psutil
    except ImportError:  # psutil 미설치 환경 대비
        return 0.0

    process = psutil.Process()
    return float(process.memory_info().rss) / 1024.0


@dataclass
class Measurement:
    """단일 측정 결과(시간/메모리)."""

    name: str
    elapsed_ms: float = 0.0
    peak_memory_kb: float = 0.0
    rss_memory_kb: float = 0.0


class PerformanceMonitor:
    """측정 결과를 누적하고 요약 통계를 산출한다."""

    def __init__(self) -> None:
        self._measurements: List[Measurement] = []

    def record(self, measurement: Measurement) -> None:
        """측정 결과를 누적한다."""
        self._measurements.append(measurement)

    def clear(self) -> None:
        """누적된 측정 결과를 초기화한다."""
        self._measurements.clear()

    def summary(self) -> Dict[str, float]:
        """누적된 측정의 응답시간/메모리 요약 통계를 반환한다."""
        if not self._measurements:
            return {}

        times = [m.elapsed_ms for m in self._measurements]
        peaks = [m.peak_memory_kb for m in self._measurements]
        rss = [m.rss_memory_kb for m in self._measurements if m.rss_memory_kb > 0]

        result: Dict[str, float] = {
            "count": float(len(times)),
            "avg_ms": sum(times) / len(times),
            "min_ms": min(times),
            "max_ms": max(times),
            "avg_peak_memory_kb": sum(peaks) / len(peaks),
        }
        if rss:
            result["avg_rss_memory_kb"] = sum(rss) / len(rss)
        return result


@contextmanager
def measure_block(name: str = "block") -> Iterator[Measurement]:
    """블록의 실행 시간과 메모리 사용량을 측정하는 컨텍스트 매니저.

    Usage:
        with measure_block("cf_fit") as m:
            model.fit(ratings)
        print(m.elapsed_ms)
    """
    tracemalloc.start()
    start = time.perf_counter()
    measurement = Measurement(name=name)

    try:
        yield measurement
    finally:
        measurement.elapsed_ms = (time.perf_counter() - start) * 1000
        _, peak = tracemalloc.get_traced_memory()
        measurement.peak_memory_kb = peak / 1024.0
        measurement.rss_memory_kb = get_rss_memory_kb()
        tracemalloc.stop()


def measure_time(func: F) -> F:
    """함수 실행 시간을 측정해 로깅하는 데코레이터.

    ``functools.wraps``로 메타데이터를 보존하므로 Flask 라우트에도 안전하게
    사용할 수 있다. (Flask는 ``__name__`` 기반으로 엔드포인트를 등록)
    """

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.info("[%s] %.2f ms", func.__name__, elapsed_ms)

    return cast(F, wrapper)

