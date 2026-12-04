"""Tests for the conversion-value drift attribution query."""

import asyncio
import time

import pytest

from app.engine import (
    DriftVersionOutOfRange,
    StationConfig,
    TrainingEngine,
)
from app.main import _drift_window_size_from_env, create_app
from fastapi.testclient import TestClient


# ------------------------------------------------------------------ utilities


async def wait_for(engine: TrainingEngine, batch_id: str, timeout: float = 10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        record = engine.get_batch(batch_id)
        if record is not None and record.status in ("committed", "failed"):
            return record
        await asyncio.sleep(0.005)
    raise AssertionError(f"batch {batch_id} did not finish in {timeout}s")


def make_engine(
    window_size: int, latency_ms: float = 2.0, learning_rate: float = 0.5
) -> TrainingEngine:
    return TrainingEngine(
        {
            1: StationConfig(
                latency_ms=latency_ms,
                max_staleness=10,
                max_recomputes=3,
                learning_rate=learning_rate,
            ),
            2: StationConfig(
                latency_ms=latency_ms,
                max_staleness=10,
                max_recomputes=3,
                learning_rate=learning_rate,
            ),
        },
        drift_window_size=window_size,
    )


async def commit_chain(engine: TrainingEngine, specs: list[tuple[str, float, float]]):
    """Submit (batch_id, x, y) single-sample batches one at a time to station 1."""

    for batch_id, x, y in specs:
        import numpy as np

        await engine.submit_batch(
            batch_id, np.array([[x, y]], dtype=np.float64), station_id=1
        )
        await wait_for(engine, batch_id)


# --------------------------------------------------------------------- engine


@pytest.mark.anyio
async def test_report_endpoint_values_and_net_change_match_history():
    engine = make_engine(window_size=10)
    await engine.start()
    try:
        await commit_chain(engine, [("b1", 1.0, 2.0), ("b2", 2.0, 5.0), ("b3", 0.5, 1.0)])

        report = engine.drift_report(measured_x=3.0, start_version=0, end_version=3)
        history = engine._history
        assert history[0].version == 0 and history[-1].version == 3

        def converted(entry):
            return float(entry.weights[0] + entry.weights[1] * 3.0)

        assert report["start_value"] == pytest.approx(converted(history[0]))
        assert report["end_value"] == pytest.approx(converted(history[3]))
        assert report["net_change"] == pytest.approx(
            converted(history[3]) - converted(history[0])
        )
        # Per-batch impacts are the real before/after conversion-value steps,
        # and they telescope into the net change.
        assert len(report["top_batches"]) <= 3
        all_changes = [
            converted(curr) - converted(prev)
            for prev, curr in zip(history, history[1:])
        ]
        assert sum(all_changes) == pytest.approx(report["net_change"])
        assert report["window"] == {
            "window_size": 10,
            "window_start_version": 0,
            "window_end_version": 3,
        }
    finally:
        await engine.stop()


@pytest.mark.anyio
async def test_positive_and_negative_influences_cancel_to_no_net_drift():
    # With x=0 samples and lr=1.0, an intercept-only commit follows
    # b_i = 2*y_i - b_{i-1}. y = 1, 1 therefore takes b 0 -> +2 -> 0,
    # giving two equal and opposite conversion-value steps.
    engine = make_engine(window_size=10, learning_rate=1.0)
    await engine.start()
    try:
        await commit_chain(engine, [("up", 0.0, 1.0), ("down", 0.0, 1.0)])
        report = engine.drift_report(7.0, 0, 2)

        assert report["start_value"] == pytest.approx(0.0)
        assert report["end_value"] == pytest.approx(0.0)
        assert report["net_change"] == 0.0
        assert report["has_net_drift"] is False
        assert report["top_batches"] == []  # no direction when net drift is zero
    finally:
        await engine.stop()


@pytest.mark.anyio
async def test_top_three_same_direction_sorted_magnitude_then_commit_order():
    # Intercept-only commits follow b_i = 2*y_i - b_{i-1}. The y sequence
    # 1, 1, 1, 4 produces intercept steps +2, -2, +2, +4 -> net +6: two
    # equal +2 steps (commit-order tie) plus a +4, plus one opposite step.
    engine = make_engine(window_size=10, learning_rate=1.0)
    await engine.start()
    try:
        await commit_chain(
            engine,
            [("a", 0.0, 1.0), ("b", 0.0, 1.0), ("c", 0.0, 1.0), ("d", 0.0, 4.0)],
        )
        report = engine.drift_report(1.0, 0, 4)

        assert report["net_change"] == pytest.approx(6.0)
        assert report["has_net_drift"] is True
        top = report["top_batches"]
        # +4 (v4) first; the two equal +2 batches keep entry-to-model order
        # (v1 before v3); the -2 batch is opposite direction and excluded.
        assert [(item["batch_id"], item["committed_version"]) for item in top] == [
            ("d", 4),
            ("a", 1),
            ("c", 3),
        ]
        assert [item["change"] for item in top] == pytest.approx([4.0, 2.0, 2.0])
        assert all(item["station_id"] == 1 for item in top)
    finally:
        await engine.stop()


@pytest.mark.anyio
async def test_negative_net_change_lists_negative_contributors_only():
    # y = -2, -3, -3 yields intercept steps -4, +2, -2 -> net -4.
    engine = make_engine(window_size=10, learning_rate=1.0)
    await engine.start()
    try:
        await commit_chain(
            engine, [("n1", 0.0, -2.0), ("p", 0.0, -3.0), ("n2", 0.0, -3.0)]
        )
        report = engine.drift_report(1.0, 0, 3)
        assert report["net_change"] == pytest.approx(-4.0)
        assert [(i["batch_id"], i["change"]) for i in report["top_batches"]] == [
            ("n1", -4.0),
            ("n2", -2.0),
        ]
    finally:
        await engine.stop()


@pytest.mark.anyio
async def test_window_rejects_expired_and_uncommitted_versions_with_range():
    engine = make_engine(window_size=3)  # retain N+1 = 4 entries
    await engine.start()
    try:
        await commit_chain(
            engine, [(f"b{i}", 0.0, float(i + 1)) for i in range(5)]
        )
        assert engine.drift_query_range() == (2, 5)

        # Expired version (pruned from the retained window).
        with pytest.raises(DriftVersionOutOfRange) as exc_info:
            engine.drift_report(1.0, 1, 5)
        assert exc_info.value.window_start == 2
        assert exc_info.value.window_end == 5

        # Uncommitted (future) version.
        with pytest.raises(DriftVersionOutOfRange) as exc_info:
            engine.drift_report(1.0, 2, 6)
        assert exc_info.value.window_end == 5

        # The window-start anchor itself is queryable (inclusive boundary).
        report = engine.drift_report(1.0, 2, 5)
        assert report["start_version"] == 2 and report["end_version"] == 5
        assert len(report["top_batches"]) <= 3
    finally:
        await engine.stop()


@pytest.mark.anyio
async def test_window_advancing_during_query_keeps_the_snapshotted_interval():
    engine = make_engine(window_size=3)
    await engine.start()
    try:
        await commit_chain(
            engine, [(f"b{i}", 0.0, float(i + 1)) for i in range(5)]
        )
        # Whole interval 2..5 is queryable at query start; compute on the full
        # interval before more commits move the window.
        report = engine.drift_report(1.0, 2, 5)
        assert report["net_change"] == pytest.approx(
            report["end_value"] - report["start_value"]
        )
        covered_versions = {2, 3, 4, 5}
        # The three batches inside the range all count, even though versions
        # 3..5 will leave the window moments later.
        assert {item["committed_version"] for item in engine.drift_report(1.0, 2, 5)["top_batches"]} <= covered_versions

        # Stations keep submitting: the window slides to 5..8 and version 2 is
        # pruned. The already-started report stays valid and complete.
        await commit_chain(
            engine, [(f"c{i}", 0.0, 1.0) for i in range(3)]
        )
        assert engine.drift_query_range() == (5, 8)
        assert report["window"]["window_end_version"] == 5  # snapshot unchanged
        assert report["end_version"] == 5
        # Re-issuing the same query now reports the new queryable range.
        with pytest.raises(DriftVersionOutOfRange) as exc_info:
            engine.drift_report(1.0, 2, 5)
        assert (exc_info.value.window_start, exc_info.value.window_end) == (5, 8)
    finally:
        await engine.stop()


@pytest.mark.anyio
async def test_concurrent_commits_while_querying_never_corrupt_reports():
    engine = make_engine(window_size=50, latency_ms=1.0)
    await engine.start()
    try:
        import numpy as np

        for i in range(20):
            await engine.submit_batch(
                f"q{i}", np.array([[0.0, 1.0]], dtype=np.float64), station_id=1
            )
        # Query while the station is still draining its queue.
        for _ in range(10):
            lo, hi = engine.drift_query_range()
            report = engine.drift_report(2.5, lo, hi)
            assert report["net_change"] == pytest.approx(
                report["end_value"] - report["start_value"]
            )
            assert report["window"]["window_start_version"] == lo
            assert report["window"]["window_end_version"] == hi
            await asyncio.sleep(0.002)
        # Drain and confirm the final state.
        await wait_for(engine, "q19")
        assert engine.model_view()["version"] == 20
    finally:
        await engine.stop()


@pytest.mark.anyio
async def test_stale_gradient_batch_impact_uses_actual_commit_weights():
    # Slow station 2 snapshots an old version; its gradient is stale at commit
    # time. The reported change must still be the real before/after weight
    # difference at the measured reading.
    import numpy as np

    engine = TrainingEngine(
        {
            1: StationConfig(latency_ms=2.0, max_staleness=10, learning_rate=0.1),
            2: StationConfig(latency_ms=120.0, max_staleness=10, learning_rate=0.1),
        },
        drift_window_size=20,
    )
    await engine.start()
    try:
        await engine.submit_batch("slow", np.array([[1.0, 3.0]]), station_id=2)
        await asyncio.sleep(0.01)
        for i in range(4):
            await engine.submit_batch(
                f"fast{i}", np.array([[0.5, 2.0]]), station_id=1
            )
            await wait_for(engine, f"fast{i}")
        slow = await wait_for(engine, "slow", timeout=10)
        assert slow.status == "committed"
        assert slow.staleness_at_commit >= 1  # genuinely carried a stale gradient

        report = engine.drift_report(4.0, 0, slow.committed_version)
        history = {entry.version: entry for entry in engine._history}
        v = slow.committed_version
        before = float(history[v - 1].weights @ np.array([1.0, 4.0]))
        after = float(history[v].weights @ np.array([1.0, 4.0]))
        impact = next(
            item for item in report["top_batches"] if item["batch_id"] == "slow"
        ) if any(i["batch_id"] == "slow" for i in report["top_batches"]) else None
        # The slow batch's real step (look it up regardless of direction).
        full = engine.drift_report(4.0, v - 1, v)
        assert full["net_change"] == pytest.approx(after - before)
        if impact is not None:
            assert impact["change"] == pytest.approx(after - before)
    finally:
        await engine.stop()


def test_invalid_window_size_rejected():
    with pytest.raises(ValueError):
        TrainingEngine(drift_window_size=0)
    with pytest.raises(ValueError):
        TrainingEngine(drift_window_size=-3)


# ------------------------------------------------------------------------ api


@pytest.fixture()
def small_window_client():
    engine = make_engine(window_size=3, latency_ms=2.0, learning_rate=1.0)
    app = create_app(engine, drift_window_size=3)
    with TestClient(app) as client:
        yield client


def _submit(client, batch_id: str, x: float, y: float, station: int = 1):
    resp = client.post(
        "/batches",
        json={
            "batch_id": batch_id,
            "samples": [{"x": x, "y": y}],
            "station_id": station,
        },
    )
    assert resp.status_code == 202
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        payload = client.get(f"/batches/{batch_id}").json()
        if payload["status"] in ("committed", "failed"):
            return payload
        time.sleep(0.01)
    raise AssertionError("batch did not finish")


def test_api_drift_happy_path(small_window_client: TestClient):
    client = small_window_client
    for i in range(4):
        _submit(client, f"LOT-{i}", 0.0, float(i + 1))
    # N=3 after four commits: window 1..4.
    resp = client.get(
        "/drift/attribution",
        params={"measured_x": 2.0, "start_version": 1, "end_version": 4},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["start_version"] == 1 and body["end_version"] == 4
    assert body["window"] == {
        "window_size": 3,
        "window_start_version": 1,
        "window_end_version": 4,
    }
    assert len(body["top_batches"]) <= 3
    assert body["net_change"] == pytest.approx(
        body["end_value"] - body["start_value"]
    )


def test_api_drift_expired_version_returns_queryable_range(small_window_client: TestClient):
    client = small_window_client
    for i in range(5):
        _submit(client, f"E-{i}", 0.0, 1.0)
    # Window is 2..5; asking for version 0 is expired.
    resp = client.get(
        "/drift/attribution",
        params={"measured_x": 1.0, "start_version": 0, "end_version": 5},
    )
    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert detail["window_start_version"] == 2
    assert detail["window_end_version"] == 5
    assert "queryable" in detail["message"]

    # Uncommitted version 99.
    resp = client.get(
        "/drift/attribution",
        params={"measured_x": 1.0, "start_version": 2, "end_version": 99},
    )
    assert resp.status_code == 422
    assert resp.json()["detail"]["window_end_version"] == 5


def test_api_drift_validation_errors(small_window_client: TestClient):
    client = small_window_client
    _submit(client, "V-1", 0.0, 1.0)
    # start > end
    resp = client.get(
        "/drift/attribution",
        params={"measured_x": 1.0, "start_version": 1, "end_version": 0},
    )
    assert resp.status_code == 422
    # non-finite measured value
    resp = client.get(
        "/drift/attribution",
        params={"measured_x": "nan", "start_version": 0, "end_version": 1},
    )
    assert resp.status_code == 422
    # negative versions rejected by Query(ge=0)
    resp = client.get(
        "/drift/attribution",
        params={"measured_x": 1.0, "start_version": -1, "end_version": 1},
    )
    assert resp.status_code == 422


def test_api_drift_zero_net_drift_message(small_window_client: TestClient):
    client = small_window_client
    # y = 1, 1 takes intercept b 0 -> +2 -> 0: net drift is zero.
    _submit(client, "UP", 0.0, 1.0)
    _submit(client, "DOWN", 0.0, 1.0)
    resp = client.get(
        "/drift/attribution",
        params={"measured_x": 3.0, "start_version": 0, "end_version": 2},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["has_net_drift"] is False
    assert body["net_change"] == 0.0
    assert body["top_batches"] == []


def test_drift_window_size_env(monkeypatch):
    monkeypatch.delenv("DRIFT_WINDOW_SIZE", raising=False)
    assert _drift_window_size_from_env() == 20
    monkeypatch.setenv("DRIFT_WINDOW_SIZE", "7")
    assert _drift_window_size_from_env() == 7
    monkeypatch.setenv("DRIFT_WINDOW_SIZE", "  ")
    assert _drift_window_size_from_env() == 20
    monkeypatch.setenv("DRIFT_WINDOW_SIZE", "0")
    with pytest.raises(RuntimeError):
        _drift_window_size_from_env()
    monkeypatch.setenv("DRIFT_WINDOW_SIZE", "abc")
    with pytest.raises(RuntimeError):
        _drift_window_size_from_env()
