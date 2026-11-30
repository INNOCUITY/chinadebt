"""DR target identity, missingness and historical availability must fail closed."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest

from ficc.data.dr_rates import admission, asof_rates, coverage, parse_bulletin, parse_chart, rate_bp


def bulletin():
    return {
        "head": {"rep_code": "200", "ts": 9999999999999},
        "data": {"lastDate": "2020-08-04"},
        "records": [
            {"instrmntCd": c, "wghtdAvgRepoRate": v, "clsngRepoRate": "1.0000"}
            for c, v in [("DR001", "1.9074"), ("DR007", "2.1144")]
        ],
    }


def test_units_missing_and_actual_zero_are_distinct():
    assert rate_bp("1.9074", "percent") == rate_bp("0.019074", "fraction") == 190.74
    assert rate_bp("0", "percent") == 0
    for value in (None, "", "--", "—"):
        assert rate_bp(value, "percent") is None
    for value in (True, "NaN", "inf", "1e1000", "bad"):
        with pytest.raises(ValueError):
            rate_bp(value, "percent")
    with pytest.raises(ValueError, match="unit"):
        rate_bp(1.9, "auto")


def test_daily_weighted_is_not_close_or_response_publication_clock():
    rows = parse_bulletin(bulletin(), "2020-08-04")
    assert [r["rate_bp"] for r in rows] == [190.74, 211.44]
    assert all(r["close_bp"] == 100 for r in rows)
    assert all(r["published_at"] is None for r in rows)
    with pytest.raises(ValueError, match="availability"):
        asof_rates(rows, "2020-08-05T09:00:00+08:00")


@pytest.mark.parametrize(
    "failure", ["stale", "error", "partial", "FDR", "duplicate", "missing", "conflict"]
)
def test_bad_daily_data_cannot_enter_target(failure):
    p = bulletin()
    if failure == "stale":
        p["data"]["lastDate"] = "2020-08-03"
    elif failure == "error":
        p["head"]["rep_code"] = 500
    elif failure == "partial":
        p["records"].pop()
    elif failure == "FDR":
        p["records"][0]["instrmntCd"] = "FDR001"
    elif failure == "duplicate":
        p["records"].append(p["records"][0].copy())
    elif failure == "missing":
        p["records"][0]["wghtdAvgRepoRate"] = "--"
    else:
        p["records"][0]["wghtdAvgRepoDebtRate"] = "2.0"
    with pytest.raises(ValueError):
        parse_bulletin(p, "2020-08-04")


def test_empty_http_success_does_not_shorten_calendar_or_create_zero():
    p = bulletin()
    p["records"] = []
    assert parse_bulletin(p, "2020-08-04") == []
    rows = parse_bulletin(bulletin(), "2020-08-04")
    result = coverage(rows, ["2020-08-03", "2020-08-04"])
    assert result["expected_dates"] == 2
    assert result["complete_pairs"] == result["missing_pairs"] == 1
    assert not result["complete"]
    with pytest.raises(ValueError, match="duplicate"):
        coverage(rows * 2, ["2020-08-04"])


def test_official_chart_uses_dr_columns_not_other_repo_series():
    line = b"2020-08-04,9,8,7,6,5,1.9074,2.1144,3\n"
    rows = parse_chart(b"\n" + line + b"\n")
    assert [r["rate_bp"] for r in rows] == [190.74, 211.44]
    with pytest.raises(ValueError, match="duplicate"):
        parse_chart(line * 2)
    with pytest.raises(ValueError, match="schema"):
        parse_chart(b"2020-08-04,1.9074,2.1144\n")


def test_late_revision_and_future_values_do_not_change_past_inputs():
    first = dict(
        date="2020-08-04", code="DR001", rate_bp=190.74, available_at="2020-08-04T22:30:00+08:00"
    )
    revised = {**first, "rate_bp": 192.0, "available_at": "2020-08-06T10:00:00+08:00"}
    cutoff = "2020-08-05T09:00:00+08:00"
    assert asof_rates([first, revised], cutoff) == [first]
    perturbed = deepcopy(revised)
    perturbed["rate_bp"] = 999
    assert asof_rates([first, perturbed], cutoff) == [first]
    assert asof_rates([first, revised], "2020-08-07T09:00:00+08:00") == [revised]
    assert asof_rates([first], "2020-08-04T20:00:00+08:00") == []
    for invalid in (None, "NaT", "2020-08-04T22:30:00", "2020-08-03T22:30:00+08:00"):
        with pytest.raises(ValueError):
            asof_rates([{**first, "available_at": invalid}], cutoff)
    with pytest.raises(ValueError, match="duplicate"):
        asof_rates([first, first], cutoff)
    with pytest.raises(ValueError, match="duplicate"):
        asof_rates([revised, first, first], "2020-08-07T09:00:00+08:00")


def test_full_history_alone_does_not_pass_point_in_time_gate():
    full = coverage(parse_bulletin(bulletin(), "2020-08-04"), ["2020-08-04"])
    result = admission(
        full,
        units_verified=True,
        historical_availability_verified=False,
        revision_handling_verified=False,
    )
    assert result["failed"] == ["historical_availability_verified", "revision_handling_verified"]
    assert not result["passed"]


def test_capture_refuses_new_rolling_fetch_after_frozen_date(tmp_path, monkeypatch):
    import fetch_dr_audit as fetcher

    def no_network(*args, **kwargs):
        pytest.fail("network must not run after the frozen capture date")

    monkeypatch.setattr(fetcher.requests, "request", no_network)
    source = dict(url="https://www.chinamoney.com.cn/example", cache="example.json", params=None)
    with pytest.raises(ValueError, match="capture date"):
        fetcher.capture(tmp_path, source, "2000-01-01")
    body = b"archived"
    (tmp_path / "example.json").write_bytes(body)
    (tmp_path / "example.json.meta.json").write_text(
        json.dumps(
            {"url": source["url"], "params": None, "sha256": hashlib.sha256(body).hexdigest()}
        )
    )
    assert fetcher.capture(tmp_path, source, "2000-01-01") == body
    (tmp_path / "example.json").write_bytes(b"modified")
    with pytest.raises(ValueError, match="identity"):
        fetcher.capture(tmp_path, source, "2000-01-01")


def test_public_audit_does_not_claim_admission_or_forward_access():
    root = Path(__file__).resolve().parents[1]
    report = json.loads((root / "reports/dr_data_coverage.json").read_text())
    assert report["recent_daily_coverage"]["complete_pairs"] == 10
    assert report["crosscheck"]["paired_values"] == 20
    assert report["crosscheck"]["max_abs_difference_bp"] == 0
    assert not report["gate"]["passed"]
    assert report["history_coverage"]["complete_pairs"] == 0
    for key in (
        "new_prediction_experiment_frozen",
        "new_prediction_experiment_run",
        "ppo_training_added",
        "forward_period_accessed",
    ):
        assert report["decision"][key] is False
