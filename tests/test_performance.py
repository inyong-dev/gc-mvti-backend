"""성능 측정 유틸리티 단위 테스트.

검증 대상: 실행 시간 측정, 메모리 측정, 측정 결과 누적/요약, 데코레이터 동작.
"""
from __future__ import annotations

import time

import pytest

from src.utils.performance import (
    Measurement,
    PerformanceMonitor,
    get_rss_memory_kb,
    measure_block,
    measure_time,
)


# ---- 메모리 측정 ---- #
def test_get_rss_memory_kb_non_negative() -> None:
    # psutil 유무와 무관하게 0 이상의 값을 반환해야 함
    value = get_rss_memory_kb()
    assert value >= 0.0


# ---- 실행 시간 측정 ---- #
def test_measure_block_elapsed_time() -> None:
    with measure_block("test_block") as m:
        time.sleep(0.001)  # 측정 대상이 될 짧은 시간 소모

    assert m.name == "test_block"
    assert m.elapsed_ms >= 0.0
    assert m.peak_memory_kb >= 0.0


# ---- 측정 결과 누적/요약 ---- #
def test_performance_monitor_summary() -> None:
    monitor = PerformanceMonitor()
    monitor.record(Measurement(name="a", elapsed_ms=10.0, peak_memory_kb=100.0))
    monitor.record(Measurement(name="b", elapsed_ms=20.0, peak_memory_kb=200.0))

    summary = monitor.summary()
    assert summary["count"] == 2.0
    assert summary["avg_ms"] == 15.0
    assert summary["min_ms"] == 10.0
    assert summary["max_ms"] == 20.0


def test_performance_monitor_empty_summary() -> None:
    monitor = PerformanceMonitor()
    assert monitor.summary() == {}


# ---- 데코레이터 ---- #
def test_measure_time_preserves_metadata_and_result() -> None:
    @measure_time
    def double(x: int) -> int:
        """입력의 두 배를 반환한다."""
        return x * 2

    # functools.wraps로 메타데이터 보존 (Flask 라우트 등록에 필요)
    assert double.__name__ == "double"
    assert double.__doc__ == "입력의 두 배를 반환한다."
    assert double(21) == 42


def test_measure_time_propagates_exception() -> None:
    @measure_time
    def boom() -> None:
        raise ValueError("boom")

    with pytest.raises(ValueError):
        boom()
