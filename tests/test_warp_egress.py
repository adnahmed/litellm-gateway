from __future__ import annotations

import os
from types import SimpleNamespace

from warp_egress.identity import credential_id, credential_slot_from_request
from warp_egress.policy import EgressAction, EgressEvent, classify_failure
from warp_egress.state import Worker, choose_worker, parse_workers


def test_same_credential_reused_across_models_has_same_id(monkeypatch):
    monkeypatch.setenv("WARP_EGRESS_FINGERPRINT_SECRET", "test-secret")
    assert credential_id("GEMINI_KEY_1") == credential_id("GEMINI_KEY_1")
    assert credential_id("GEMINI_KEY_1") != credential_id("GEMINI_KEY_2")


def test_resolve_existing_generated_quota_metadata():
    data = {
        "litellm_params": {
            "model": "gemini/gemini-x",
            "metadata": {
                "quota_lane": "lane-a",
                "quota_credential": "GEMINI_KEY_1",
            },
        },
        "model_info": {"id": "lane-a:slot1"},
    }
    assert credential_slot_from_request(data, {"lane-a": "GEMINI_KEY_1"}) == "GEMINI_KEY_1"


def test_resolve_lane_fallback():
    data = {"model": "lane-a"}
    assert credential_slot_from_request(data, {"lane-a": "ZEN_KEY_3"}) == "ZEN_KEY_3"


def test_429_never_rotates():
    exc = RuntimeError("429 Too Many Requests")
    exc.status_code = 429  # type: ignore[attr-defined]
    event, action = classify_failure(exc)
    assert event == EgressEvent.PROVIDER_429
    assert action == EgressAction.LET_LITELLM_HANDLE


def test_connect_error_marks_worker_failure():
    class APIConnectionError(Exception):
        pass
    event, action = classify_failure(APIConnectionError("connection refused by proxy"))
    assert event == EgressEvent.EGRESS_CONNECT_ERROR
    assert action == EgressAction.MARK_WORKER_FAILURE


def test_worker_selection_is_sticky_and_dedupes_exit_ips():
    workers = [
        Worker("warp-01", "http://warp-01:8080", True, "active", "1.1.1.1", "FRA", 1, 0),
        Worker("warp-02", "http://warp-02:8080", True, "active", "1.1.1.1", "FRA", 1, 0),
        Worker("warp-03", "http://warp-03:8080", True, "active", "2.2.2.2", "AMS", 1, 0),
    ]
    a = choose_worker("cred_abc", workers)
    b = choose_worker("cred_abc", list(reversed(workers)))
    assert a is not None and b is not None
    assert a.worker_id == b.worker_id
    assert a.worker_id in {"warp-01", "warp-03"}  # warp-02 is duplicate exit and deduped


def test_parse_workers():
    assert parse_workers("warp-01=http://warp-01:8080,warp-02=http://warp-02:8080") == {
        "warp-01": "http://warp-01:8080",
        "warp-02": "http://warp-02:8080",
    }


def test_worker_selection_excludes_reserved_worker_and_exit():
    workers = [
        Worker("warp-01", "http://warp-01:8080", True, "active", "1.1.1.1", "FRA", 1, 0, "1.1.1.1", True, 1),
        Worker("warp-02", "http://warp-02:8080", True, "active", "2.2.2.2", "AMS", 1, 0, "2.2.2.2", True, 1),
        Worker("warp-03", "http://warp-03:8080", True, "active", "3.3.3.3", "LHR", 1, 0, "3.3.3.3", True, 1),
    ]
    selected = choose_worker(
        "cred_new",
        workers,
        excluded_worker_ids={"warp-01"},
        excluded_exit_ips={"2.2.2.2"},
        require_verified_exit=True,
    )
    assert selected is not None
    assert selected.worker_id == "warp-03"
    assert selected.exit_ip == "3.3.3.3"


def test_strict_worker_selection_rejects_unverified_exit():
    workers = [
        Worker("warp-01", "http://warp-01:8080", True, "active", "1.1.1.1", "FRA", 1, 0, None, False, 0),
        Worker("warp-02", "http://warp-02:8080", True, "active", "2.2.2.2", "AMS", 1, 0, "2.2.2.2", True, 1),
    ]
    selected = choose_worker("cred_new", workers, require_verified_exit=True)
    assert selected is not None
    assert selected.worker_id == "warp-02"


def test_rotation_can_exclude_previous_public_exit_even_if_another_worker_has_it():
    workers = [
        Worker("warp-01", "http://warp-01:8080", True, "active", "1.1.1.1", "FRA", 1, 0, "1.1.1.1", True, 1),
        Worker("warp-02", "http://warp-02:8080", True, "active", "1.1.1.1", "FRA", 1, 0, "1.1.1.1", True, 1),
        Worker("warp-03", "http://warp-03:8080", True, "active", "2.2.2.2", "AMS", 1, 0, "2.2.2.2", True, 1),
    ]
    selected = choose_worker(
        "cred_existing",
        workers,
        generation=1,
        excluded_worker_ids={"warp-01"},
        excluded_exit_ips={"1.1.1.1"},
        require_verified_exit=True,
    )
    assert selected is not None
    assert selected.worker_id == "warp-03"
    assert selected.exit_ip == "2.2.2.2"
