"""Offline tests for the uploader's round loop (models #14).

Synthetic data only — no HTTP, no model containers. They cover the two ways a computed
forecast used to be thrown away:

* **No retry on upload failure.** A ~35 s API outage on 2026-07-22 cost three models their
  round 11522 forecasts. Transient failures must be retried; deterministic ones must not.
* **Settling a round that never submitted.** `process_challenge` returned True regardless
  of whether any upload landed, so the loop retired the round and the forecast was lost.
  A round is settled only once every model has uploaded or the window has closed — and a
  retry must not re-submit the models that already landed.
"""
import importlib.util
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import requests

SRC = Path(__file__).resolve().parents[1] / "src" / "main.py"
# main.py imports its sibling modules the way `python src/main.py` finds them.
sys.path.insert(0, str(SRC.parent))

# The module creates its log directory at import time and defaults to /app/logs, which
# only exists inside the container. Point it somewhere writable before importing.
os.environ.setdefault("LOG_DIR", tempfile.mkdtemp(prefix="uploader-test-logs-"))


def _load():
    spec = importlib.util.spec_from_file_location("uploader", SRC)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m = _load()

BASE = datetime(2026, 9, 22, 12, 0, tzinfo=timezone.utc)
FREQ = timedelta(hours=1)
OPEN_ROUND = {
    "id": 11522, "name": "FINGRID", "frequency": "PT1H", "horizon": "PT3H",
    "registration_end": "2099-01-01T00:00:00Z",
}
CLOSED_ROUND = dict(OPEN_ROUND, registration_end="2020-01-01T00:00:00Z")
MODELS = [("container-a", "Vendor/A"), ("container-b", "Vendor/B")]


class Resp:
    def __init__(self, body):
        self._body = body

    def json(self):
        return self._body


def _accepted(**overrides):
    body = {"success": True, "points_inserted": 6, "probabilistic_points_inserted": 6,
            "errors": [], "warnings": []}
    body.update(overrides)
    return Resp(body)


def _http_error(status):
    resp = requests.Response()
    resp.status_code = status
    return requests.exceptions.HTTPError(f"{status}", response=resp)


FORECASTS = [{"series": "s", "forecasts": [{"ts": "x", "value": 1.0} for _ in range(3)]},
             {"series": "t", "forecasts": [{"ts": "x", "value": 2.0} for _ in range(3)]}]


# --- which upload failures are worth retrying (models #14) -------------------

@pytest.mark.parametrize("exc", [
    requests.exceptions.ConnectionError("refused"),
    requests.exceptions.Timeout("slow"),
    _http_error(502),
    _http_error(500),
])
def test_transient_failures_are_retryable(exc):
    assert m._is_retryable(exc) is True


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_client_errors_are_not_retryable(status):
    """Including `400 Registration has ended` — retrying only burns the window."""
    assert m._is_retryable(_http_error(status)) is False


def test_upload_retries_a_transient_failure_then_succeeds(monkeypatch):
    calls = []

    def flaky(path, json_data, timeout=None):
        calls.append(1)
        if len(calls) < 3:
            raise requests.exceptions.ConnectionError("refused")
        return _accepted()

    monkeypatch.setattr(m, "http_post", flaky)
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    assert m.upload_forecasts(1, "mdl", FORECASTS)["points_inserted"] == 6
    assert len(calls) == 3


def test_upload_does_not_retry_a_client_error(monkeypatch):
    calls = []

    def refuse(path, json_data, timeout=None):
        calls.append(1)
        raise _http_error(400)

    monkeypatch.setattr(m, "http_post", refuse)
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    with pytest.raises(requests.exceptions.HTTPError):
        m.upload_forecasts(1, "mdl", FORECASTS)
    assert calls == [1]


def test_upload_stops_retrying_once_the_deadline_passed(monkeypatch):
    calls = []

    def down(path, json_data, timeout=None):
        calls.append(1)
        raise requests.exceptions.ConnectionError("refused")

    monkeypatch.setattr(m, "http_post", down)
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    past = datetime.now(timezone.utc) - timedelta(minutes=1)
    with pytest.raises(requests.exceptions.ConnectionError):
        m.upload_forecasts(1, "mdl", FORECASTS, deadline=past)
    assert calls == [1], "no retry once the window is gone"


# --- the response is verified, not assumed (ts-arena #21, carried across) ----

def test_partially_rejected_201_raises(monkeypatch):
    monkeypatch.setattr(m, "http_post", lambda *a, **k: _accepted(
        points_inserted=3, errors=["Unknown challenge_series_name 't'"]))
    with pytest.raises(m.UploadRejected):
        m.upload_forecasts(1, "mdl", FORECASTS)


def test_short_insert_without_errors_still_raises(monkeypatch):
    monkeypatch.setattr(m, "http_post", lambda *a, **k: _accepted(points_inserted=3))
    with pytest.raises(m.UploadRejected):
        m.upload_forecasts(1, "mdl", FORECASTS)


def test_advisories_alone_do_not_fail_the_upload(monkeypatch):
    monkeypatch.setattr(m, "http_post", lambda *a, **k: _accepted(
        errors=["repaired 2 quantile crossings"], warnings=["repaired 2 quantile crossings"]))
    assert m.upload_forecasts(1, "mdl", FORECASTS)["points_inserted"] == 6


def test_works_against_an_api_portal_without_the_new_fields(monkeypatch):
    monkeypatch.setattr(m, "http_post", lambda *a, **k: Resp(
        {"success": True, "forecasts_inserted": 6}))
    assert m.upload_forecasts(1, "mdl", FORECASTS)["forecasts_inserted"] == 6


# --- a round is settled only by a real submission (models #14) ---------------

@pytest.fixture
def uploader(monkeypatch, tmp_path):
    monkeypatch.setattr(m, "PARTICIPATION_LOG_FILE", str(tmp_path / "participation.csv"))
    monkeypatch.setattr(m, "get_context_data", lambda rid: [
        {"challenge_series_name": "s",
         "data": [{"ts": (BASE + i * FREQ).isoformat(), "value": float(i)} for i in range(4)]}
    ])
    monkeypatch.setattr(m, "predict_with_model",
                        lambda *a, **k: [[{"ts": "x", "value": 1.0} for _ in range(3)]])
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    return m


def test_a_fully_accepted_round_is_settled(uploader, monkeypatch):
    monkeypatch.setattr(m, "upload_forecasts", lambda *a, **k: {"points_inserted": 3})
    submitted = set()
    assert m.process_challenge(OPEN_ROUND, MODELS, submitted=submitted) is True
    assert submitted == {"Vendor/A", "Vendor/B"}


def test_transient_upload_failure_leaves_the_round_open_for_retry(uploader, monkeypatch):
    """Round 11522: the forecast was computed, the upload failed, the round was retired."""
    monkeypatch.setattr(m, "upload_forecasts", lambda *a, **k: (_ for _ in ()).throw(
        requests.exceptions.ConnectionError("refused")))
    assert m.process_challenge(OPEN_ROUND, MODELS) is False


def test_a_refused_upload_does_not_keep_the_round_open(uploader, monkeypatch):
    """Content the platform refused is deterministic. Re-predicting 30 models every poll
    until the window closes would burn the GPU to be refused identically."""
    monkeypatch.setattr(m, "upload_forecasts",
                        lambda *a, **k: (_ for _ in ()).throw(m.UploadRejected("unknown series")))
    refused = set()
    assert m.process_challenge(OPEN_ROUND, MODELS, refused=refused) is True
    assert refused == {"Vendor/A", "Vendor/B"}


def test_a_refused_model_is_not_re_predicted_on_a_later_pass(uploader, monkeypatch):
    """Mixed round: A refused, B transient. Only B comes back."""
    predicted = []
    monkeypatch.setattr(m, "predict_with_model", lambda name, *a, **k: (
        predicted.append(name) or [[{"ts": "x", "value": 1.0} for _ in range(3)]]))

    def outcome(round_id, model_name, forecasts, deadline=None):
        if model_name == "container-a":
            raise m.UploadRejected("unknown series")
        raise requests.exceptions.ConnectionError("refused")

    monkeypatch.setattr(m, "upload_forecasts", outcome)
    submitted, refused = set(), set()
    assert m.process_challenge(OPEN_ROUND, MODELS,
                               submitted=submitted, refused=refused) is False
    assert refused == {"Vendor/A"} and submitted == set()

    m.process_challenge(OPEN_ROUND, MODELS, submitted=submitted, refused=refused, retry=1)
    assert predicted == ["container-a", "container-b", "container-b"]


def test_retry_does_not_resubmit_the_models_that_already_landed(uploader, monkeypatch):
    calls = []

    def flaky(round_id, model_name, forecasts, deadline=None):
        calls.append(model_name)
        if model_name == "container-b":
            raise requests.exceptions.ConnectionError("transient")
        return {"points_inserted": 3}

    monkeypatch.setattr(m, "upload_forecasts", flaky)
    submitted = set()
    assert m.process_challenge(OPEN_ROUND, MODELS, submitted=submitted) is False
    assert submitted == {"Vendor/A"}

    m.process_challenge(OPEN_ROUND, MODELS, submitted=submitted, retry=1)
    assert calls == ["container-a", "container-b", "container-b"]


def test_no_context_data_is_a_retry_not_a_completion(uploader, monkeypatch):
    monkeypatch.setattr(m, "get_context_data", lambda rid: [])
    assert m.process_challenge(OPEN_ROUND, MODELS) is False


def test_every_retry_path_stops_at_the_deadline(uploader, monkeypatch):
    monkeypatch.setattr(m, "get_context_data", lambda rid: [])
    assert m.process_challenge(CLOSED_ROUND, MODELS) is True

    monkeypatch.setattr(m, "get_context_data", lambda rid: [
        {"challenge_series_name": "s",
         "data": [{"ts": (BASE + i * FREQ).isoformat(), "value": float(i)} for i in range(4)]}
    ])
    monkeypatch.setattr(m, "upload_forecasts", lambda *a, **k: (_ for _ in ()).throw(
        requests.exceptions.ConnectionError("refused")))
    assert m.process_challenge(CLOSED_ROUND, MODELS) is True


def test_a_round_with_no_usable_deadline_counts_as_open():
    assert m.registration_is_open({"id": 1}) is True
    assert m.registration_is_open({"id": 1, "registration_end": "not a date"}) is True
    assert m.registration_deadline({"id": 1}) is None


# --- uploads run in the background while the next model predicts -------------

import threading  # noqa: E402

THREE = MODELS + [("container-c", "Vendor/C")]


class Runs:
    """Stands in for ModelRunsWriter: keeps the rows and the thread that wrote each."""

    def __init__(self):
        self.rows, self.threads = [], []

    def record(self, row):
        self.rows.append(row)
        self.threads.append(threading.current_thread().name)
        return True


def test_the_next_model_predicts_while_the_previous_one_uploads(uploader, monkeypatch):
    """Upload POSTs in between the predictions pushed the tail of the roster out of
    15-minute windows."""
    b_predicting = threading.Event()

    def predict(name, *a, **k):
        if name == "container-b":
            b_predicting.set()
        return [[{"ts": "x", "value": 1.0} for _ in range(3)]]

    overlapped = []

    def upload(round_id, model_name, forecasts, deadline=None):
        if model_name == "container-a":
            overlapped.append(b_predicting.wait(timeout=5))
        return {"points_inserted": 3}

    monkeypatch.setattr(m, "predict_with_model", predict)
    monkeypatch.setattr(m, "upload_forecasts", upload)
    assert m.process_challenge(OPEN_ROUND, MODELS) is True
    assert overlapped == [True], "container-a's upload did not overlap container-b's prediction"


def test_uploads_keep_roster_order_and_the_round_waits_for_them(uploader, monkeypatch):
    done = []

    def upload(round_id, model_name, forecasts, deadline=None):
        if model_name == "container-a":
            threading.Event().wait(0.2)  # slower than the remaining predictions
        done.append(model_name)
        return {"points_inserted": 3}

    monkeypatch.setattr(m, "upload_forecasts", upload)
    submitted = set()
    assert m.process_challenge(OPEN_ROUND, THREE, submitted=submitted) is True
    assert done == ["container-a", "container-b", "container-c"]
    assert submitted == {"Vendor/A", "Vendor/B", "Vendor/C"}


def test_a_slow_failing_upload_still_keeps_the_round_open(uploader, monkeypatch):
    """The verdict on the round must wait for the last upload, not race it."""
    def upload(round_id, model_name, forecasts, deadline=None):
        if model_name == "container-b":
            threading.Event().wait(0.2)
            raise requests.exceptions.ConnectionError("refused")
        return {"points_inserted": 3}

    monkeypatch.setattr(m, "upload_forecasts", upload)
    submitted = set()
    assert m.process_challenge(OPEN_ROUND, MODELS, submitted=submitted) is False
    assert submitted == {"Vendor/A"}


def test_each_run_row_keeps_its_own_model_s_numbers(uploader, monkeypatch):
    """The worker writes the row after the loop has moved on to the next model. It must
    not pick up the next model's metrics or timings."""
    runs = Runs()
    monkeypatch.setattr(m, "MODEL_RUNS", runs)
    inference = {"container-a": 100, "container-b": 200, "container-c": 300}
    b_done = threading.Event()

    def predict(name, histories, horizon, freq, metrics_out=None):
        metrics_out.update({"inference_ms": inference[name]})
        if name == "container-c":
            b_done.set()
            return None  # a predict failure is written by the worker too
        return [[{"ts": "x", "value": 1.0} for _ in range(3)]]

    def upload(round_id, model_name, forecasts, deadline=None):
        if model_name == "container-a":
            b_done.wait(timeout=5)
        return {"points_inserted": 3}

    monkeypatch.setattr(m, "predict_with_model", predict)
    monkeypatch.setattr(m, "upload_forecasts", upload)
    m.process_challenge(OPEN_ROUND, THREE)

    got = {r["model_name"]: (r["inference_ms"], r["config_name"], r["status"], r["failed_stage"])
           for r in runs.rows}
    assert got == {"container-a": (100, "Vendor/A", "SUCCESS", None),
                   "container-b": (200, "Vendor/B", "SUCCESS", None),
                   "container-c": (300, "Vendor/C", "FAILURE", "predict")}
    assert [r["model_name"] for r in runs.rows] == ["container-a", "container-b", "container-c"]
    assert len(set(runs.threads)) == 1 and runs.threads[0].startswith("upload"), \
        "one writer thread for model_runs"


def test_background_upload_can_be_turned_off(uploader, monkeypatch):
    monkeypatch.setattr(m, "BACKGROUND_UPLOAD", False)
    runs = Runs()
    monkeypatch.setattr(m, "MODEL_RUNS", runs)
    monkeypatch.setattr(m, "upload_forecasts", lambda *a, **k: {"points_inserted": 3})
    submitted = set()
    assert m.process_challenge(OPEN_ROUND, MODELS, submitted=submitted) is True
    assert submitted == {"Vendor/A", "Vendor/B"}
    assert set(runs.threads) == {threading.main_thread().name}


def test_a_raising_prediction_is_recorded_by_the_worker_in_roster_order(uploader, monkeypatch):
    runs = Runs()
    monkeypatch.setattr(m, "MODEL_RUNS", runs)

    def predict(name, *a, **k):
        if name == "container-b":
            raise RuntimeError("controller 500")
        return [[{"ts": "x", "value": 1.0} for _ in range(3)]]

    monkeypatch.setattr(m, "predict_with_model", predict)
    monkeypatch.setattr(m, "upload_forecasts", lambda *a, **k: {"points_inserted": 3})
    assert m.process_challenge(OPEN_ROUND, THREE) is False
    assert [(r["model_name"], r["status"], r["failed_stage"]) for r in runs.rows] == [
        ("container-a", "SUCCESS", None),
        ("container-b", "FAILURE", "predict"),
        ("container-c", "SUCCESS", None)]
    assert "controller 500" in runs.rows[1]["error_message"]
    assert len(set(runs.threads)) == 1 and runs.threads[0].startswith("upload")


def test_no_prediction_once_registration_has_closed(uploader, monkeypatch):
    """Models left when the window closes are skipped, not predicted to be refused."""
    closes = datetime.now(timezone.utc) + timedelta(seconds=0.3)
    round_ = dict(OPEN_ROUND, registration_end=closes.isoformat())
    predicted = []

    def predict(name, *a, **k):
        predicted.append(name)
        threading.Event().wait(0.4)  # the window closes during the first prediction
        return [[{"ts": "x", "value": 1.0} for _ in range(3)]]

    monkeypatch.setattr(m, "predict_with_model", predict)
    monkeypatch.setattr(m, "upload_forecasts", lambda *a, **k: (_ for _ in ()).throw(
        _http_error(400)))
    assert m.process_challenge(round_, THREE) is True
    assert predicted == ["container-a"]
    rows = Path(m.PARTICIPATION_LOG_FILE).read_text()
    assert rows.count("registration closed before prediction") == 2


def test_the_upload_timeout_never_outlasts_the_window(monkeypatch):
    monkeypatch.setattr(m, "UPLOAD_TIMEOUT", 60.0)
    now = datetime.now(timezone.utc)
    assert m.upload_timeout(None) == 60.0
    assert m.upload_timeout(now + timedelta(minutes=10)) == 60.0
    assert 15 < m.upload_timeout(now + timedelta(seconds=20)) <= 20
    assert m.upload_timeout(now - timedelta(seconds=5)) == 5.0


def test_the_upload_post_gets_the_bounded_timeout(monkeypatch):
    seen = []
    monkeypatch.setattr(m, "http_post", lambda path, json_data, timeout=None: (
        seen.append(timeout) or _accepted()))
    m.upload_forecasts(1, "mdl", FORECASTS,
                       deadline=datetime.now(timezone.utc) + timedelta(seconds=30))
    assert len(seen) == 1 and 25 < seen[0] <= 30
