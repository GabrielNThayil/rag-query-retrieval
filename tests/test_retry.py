"""Unit tests for the retry and circuit-breaker utilities (no external services needed)."""
import time

import pytest

from app.utils.retry import (
    CircuitBreaker,
    CircuitBreakerConfig,
    CircuitBreakerError,
    CircuitBreakerState,
    RetryConfig,
    RetryManager,
)


def fast_retry(**overrides) -> RetryManager:
    cfg = dict(max_attempts=3, base_delay=0.0, jitter=False)
    cfg.update(overrides)
    return RetryManager(RetryConfig(**cfg))


class Flaky:
    """Fails `failures` times, then succeeds."""

    def __init__(self, failures: int, exc: type = ConnectionError):
        self.failures = failures
        self.exc = exc
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.exc("transient")
        return "ok"


def test_retry_succeeds_after_transient_failures():
    fn = Flaky(failures=2)
    assert fast_retry().retry(fn) == "ok"
    assert fn.calls == 3


def test_retry_gives_up_and_reraises_last_error():
    fn = Flaky(failures=5)
    with pytest.raises(ConnectionError):
        fast_retry(max_attempts=3).retry(fn)
    assert fn.calls == 3


def test_non_retryable_exception_is_not_retried():
    fn = Flaky(failures=5, exc=KeyError)
    manager = fast_retry(retryable_exceptions=(ConnectionError,))
    with pytest.raises(KeyError):
        manager.retry(fn)
    assert fn.calls == 1


@pytest.mark.parametrize(
    "strategy, expected",
    [
        ("exponential", [1.0, 2.0, 4.0, 8.0]),
        ("linear", [1.0, 2.0, 3.0, 4.0]),
        ("fixed", [1.0, 1.0, 1.0, 1.0]),
    ],
)
def test_backoff_strategies(strategy, expected):
    manager = fast_retry(base_delay=1.0, backoff_strategy=strategy)
    assert [manager._calculate_delay(a) for a in range(4)] == expected


def test_backoff_is_capped_at_max_delay():
    manager = fast_retry(base_delay=1.0, max_delay=5.0)
    assert manager._calculate_delay(10) == 5.0


def test_jitter_keeps_delay_between_half_and_full():
    manager = fast_retry(base_delay=1.0, jitter=True)
    for _ in range(200):
        assert 4.0 <= manager._calculate_delay(3) <= 8.0


def failing():
    raise ConnectionError("down")


def test_circuit_breaker_opens_after_threshold_and_fails_fast():
    cb = CircuitBreaker(CircuitBreakerConfig(failure_threshold=3, recovery_timeout=60))
    for _ in range(3):
        with pytest.raises(ConnectionError):
            cb.call(failing)
    assert cb.state == CircuitBreakerState.OPEN
    # While open, calls are rejected without touching the service.
    with pytest.raises(CircuitBreakerError):
        cb.call(lambda: "should not run")


def test_circuit_breaker_success_resets_failure_count_when_closed():
    cb = CircuitBreaker(CircuitBreakerConfig(failure_threshold=3))
    for _ in range(2):
        with pytest.raises(ConnectionError):
            cb.call(failing)
    assert cb.call(lambda: "ok") == "ok"
    assert cb.failure_count == 0
    assert cb.state == CircuitBreakerState.CLOSED


def test_circuit_breaker_half_open_recovers_after_successes():
    cb = CircuitBreaker(
        CircuitBreakerConfig(failure_threshold=1, recovery_timeout=0.01, success_threshold=2)
    )
    with pytest.raises(ConnectionError):
        cb.call(failing)
    assert cb.state == CircuitBreakerState.OPEN
    time.sleep(0.02)
    assert cb.call(lambda: 1) == 1
    assert cb.state == CircuitBreakerState.HALF_OPEN
    assert cb.call(lambda: 2) == 2
    assert cb.state == CircuitBreakerState.CLOSED


def test_circuit_breaker_half_open_failure_trips_again():
    cb = CircuitBreaker(CircuitBreakerConfig(failure_threshold=1, recovery_timeout=0.01))
    with pytest.raises(ConnectionError):
        cb.call(failing)
    time.sleep(0.02)
    with pytest.raises(ConnectionError):
        cb.call(failing)
    assert cb.state == CircuitBreakerState.OPEN


async def test_async_circuit_breaker_call():
    cb = CircuitBreaker(CircuitBreakerConfig(failure_threshold=1))

    async def ok():
        return "async-ok"

    assert await cb.acall(ok) == "async-ok"
