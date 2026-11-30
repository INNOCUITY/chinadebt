"""长 CSV、来源标签和页面发布日期不能替代目标本身的证据。"""

import json
from pathlib import Path

import pandas as pd
import pytest
from audit_dr_public_archives import paired_rows, published_table


def test_long_shibor_history_is_not_dr_history():
    frame = pd.DataFrame(
        {"trade_date": ["20061008", "20240102"], "dr001_pct": [None, 1.5], "dr007_pct": [None, 1.6]}
    )
    assert paired_rows(frame, "2026-12-01").trade_date.tolist() == ["20240102"]
    frame.loc[0, "trade_date"] = None
    with pytest.raises(ValueError, match="missing candidate date"):
        paired_rows(frame, "2026-12-01")


@pytest.mark.parametrize("dates", [["20240102", "20240102"], ["20240102", "20261201"]])
def test_duplicate_and_forward_observations_fail(dates):
    frame = pd.DataFrame({"trade_date": dates, "dr001_pct": [1.5, 1.5], "dr007_pct": [1.6, 1.6]})
    with pytest.raises(ValueError, match="duplicate or protected"):
        paired_rows(frame, "2026-12-01")


def test_publication_date_without_vintage_stays_an_unverified_display():
    body = (
        b'<a href="https://example.invalid/fixing">PRIMARY</a><table><tr><th>DATE</th></tr></table>'
    )
    with pytest.raises(ValueError, match="schema"):
        published_table(body, "2026-12-01")
    html = """<a href="https://example.invalid/fixing">主序列官方来源</a><table>
    <tr><th>统计期</th><th>值</th><th>发布日期</th><th>来源 / 批次</th><th>修订</th></tr>
    <tr><td>2025-11-10</td><td>1.5 %</td><td>2025-11-10</td><td>Example</td><td>未标记</td></tr></table>"""
    rows, link = published_table(html.encode(), "2026-12-01")
    assert rows[0]["rate_bp"] == 150 and rows[0]["revision"] == "未标记"
    assert "available_at" not in rows[0] and link.endswith("/fixing")
    with pytest.raises(ValueError, match="missing historical value"):
        published_table(html.replace("1.5 %", "-- %").encode(), "2026-12-01")
    with pytest.raises(ValueError, match="schema"):
        published_table(b"<table></table>", "2026-12-01")


def test_official_looking_row_labels_cannot_admit_synthetic_values():
    root = Path(__file__).resolve().parents[1]
    report = json.loads((root / "reports/dr_public_archive_search.json").read_text())
    demo = report["github_candidate"]
    assert demo["both_values_match_demo"] == demo["candidate_pairs"] == 520
    assert demo["matching_rows_with_official_adapter_label"] == 484
    assert not demo["admitted"] and not report["published_page"]["admitted"]
    assert report["decision"]["new_admitted_historical_pairs"] == 0
    assert not any(
        report["decision"][k]
        for k in (
            "data_gate_passed",
            "prediction_frozen_or_run",
            "ppo_added",
            "forward_period_accessed",
        )
    )
