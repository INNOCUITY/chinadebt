"""离线复核 DR 数据来源、字段、覆盖与准入；失败不触发模型或替代目标。"""

import argparse
import hashlib
import json
from pathlib import Path

from audit_funding_announcements import read, verified
from bs4 import BeautifulSoup
from fetch_funding_announcements import dump

from ficc.data.dr_rates import CODES, admission, coverage, parse_bulletin, parse_chart
from ficc.data.funding_announcements import calendar_sessions

PLAN = Path("config/baselines/dr_data_audit.json")


def audit(root, plan):
    bodies = {}
    for source in plan["sources"]:
        path = root / source["cache"]
        body, meta = verified(path, source["url"], source["sha256"])
        if (
            meta.get("params") != source.get("params")
            or meta.get("http_status", 200) != source["http_status"]
        ):
            raise ValueError("source request identity or HTTP status changed")
        bodies[source["cache"]] = body
    chart = parse_chart(bodies["probes/rolling-dr.txt"])
    if any(r["date"] >= plan["protected_forward_start"] for r in chart):
        raise ValueError("protected forward observation in source snapshot")
    # 页面列位置和加权字段是证据的一部分；网站改版不能静默续用旧映射。
    chart_page = bodies["pages/prr-chart.txt"].decode()
    if (
        "chartData['DR001'].unshift(vArr[6])" not in chart_page
        or "chartData['DR007'].unshift(vArr[7])" not in chart_page
    ):
        raise ValueError("official chart mapping changed")
    daily_page = BeautifulSoup(bodies["pages/daily-repo.txt"], "html.parser")
    heading = daily_page.select_one("[data-name=wghtdAvgRepoRate]")
    if heading is None or heading.get_text(strip=True) != "加权利率(%)":
        raise ValueError("official weighted unit changed")
    live = BeautifulSoup(
        json.loads(bodies["probes/note-live.txt"])["data"]["rmkCn"], "html.parser"
    ).get_text(" ", strip=True)
    daily = BeautifulSoup(
        json.loads(bodies["probes/note-daily.txt"])["data"]["rmkCn"], "html.parser"
    ).get_text(" ", strip=True)
    if "15分钟" not in live or "22:00-22:30" not in daily or "最近的有成交交易日" not in daily:
        raise ValueError("publication/source-carry rule changed")
    probes, observations = [], []
    for day in plan["probe_dates"]:
        if day >= plan["protected_forward_start"]:
            raise ValueError("protected forward query")
        payload = json.loads(bodies[f"probes/{day}.json"])
        rows = parse_bulletin(payload, day)
        observations.extend(rows)
        probes.append(
            dict(
                requested_date=day,
                returned_date=payload["data"]["lastDate"],
                server_advertised_start=payload["data"]["startDate"],
                server_advertised_end=payload["data"]["endDate"],
                status="observed_pair" if rows else "empty_not_zero",
                pair_count=len(rows) // 2,
            )
        )
    lookup = {(r["date"], r["code"]): r for r in chart}
    comparisons = []
    for row in observations:
        reference = lookup.get((row["date"], row["code"]))
        if reference is not None and reference["rate_bp"] is not None:
            comparisons.append(abs(row["rate_bp"] - reference["rate_bp"]))
    if not comparisons or max(comparisons) > 1e-9:
        raise ValueError("daily weighted rates and chart differ")
    calendar_path = Path(plan["calendar_path"])
    if hashlib.sha256(calendar_path.read_bytes()).hexdigest() != plan["calendar_sha256"]:
        raise ValueError("independent history calendar changed")
    sessions = calendar_sessions(read(calendar_path))
    expected = [d for d in sessions if plan["history_scope"][0] <= d <= plan["history_scope"][1]]
    # 滚动曲线不与日报重复拼接：分别核对各自覆盖；重复不是新增样本。
    combined = dict(lookup)
    combined.update({(r["date"], r["code"]): r for r in observations})
    history = coverage(list(combined.values()), expected)
    recent_calendar = Path(plan["recent_calendar_path"])
    if hashlib.sha256(recent_calendar.read_bytes()).hexdigest() != plan["recent_calendar_sha256"]:
        raise ValueError("independent recent calendar changed")
    recent_sessions = read(recent_calendar)["sessions"]
    recent_expected = [
        d for d in recent_sessions if plan["recent_scope"][0] <= d <= plan["recent_scope"][1]
    ]
    recent_coverage = coverage(observations, recent_expected)
    if not recent_coverage["complete"] or len(comparisons) != 2 * len(recent_expected):
        raise ValueError("recent daily/chart crosscheck incomplete")
    dates = sorted({r["date"] for r in chart})
    gate = admission(
        history,
        units_verified=True,
        historical_availability_verified=plan["historical_availability_verified"],
        revision_handling_verified=plan["revision_handling_verified"],
    )
    result = dict(
        version="dr-data-audit-v1",
        as_of=plan["as_of"],
        source_config_sha256=hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
        history_scope=plan["history_scope"],
        history_coverage=history,
        recent_daily_coverage=recent_coverage,
        rolling_chart=dict(
            first=dates[0],
            last=dates[-1],
            distinct_dates=len(dates),
            observed_by_code={
                c: sum(r["code"] == c and r["rate_bp"] is not None for r in chart) for c in CODES
            },
            scope="Current rolling snapshot; not an independent training or confirmation set.",
        ),
        daily_probes=probes,
        crosscheck=dict(
            paired_values=len(comparisons),
            max_abs_difference_bp=max(comparisons),
            same_day_close_differs_from_weighted=sum(
                r["close_bp"] is not None and abs(r["close_bp"] - r["rate_bp"]) > 1e-9
                for r in observations
            ),
        ),
        units=dict(
            official_daily="percent",
            canonical="basis_points",
            percent_to_bp_multiplier=100,
            field="wghtdAvgRepoRate",
            do_not_substitute=["clsngRepoRate", "latestRate", "FDR001", "FDR007"],
        ),
        publication=dict(
            live_update_minutes=15,
            daily_update_window_current="22:00-22:30 Asia/Shanghai",
            no_trade_display="May keep the last traded business date; returned date must match the requested date.",
            historical_first_release_verified=False,
            response_clock_is_publication_time=False,
            extra_day_delay_solves_revisions=False,
        ),
        revision=plan["revision_evidence"],
        other_sources=plan["other_sources"],
        gate=gate,
        decision=dict(
            new_prediction_experiment_frozen=False,
            new_prediction_experiment_run=False,
            ppo_training_added=False,
            forward_period_accessed=False,
            route="Continue public historical-target provenance work; no model execution on incomplete data.",
            ppo_assessment="Rate forecasting is supervised prediction. Only consider control/RL after an action-dependent cash/inventory/cost task and predictive or economic increment are demonstrated.",
        ),
        sources=[
            {k: s[k] for k in ("cache", "url", "sha256", "http_status")} for s in plan["sources"]
        ],
    )
    dump(root / "audited_daily.json", observations)
    dump(root / "audit.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("datasets/dr-audit-v1"))
    p.add_argument("--plan", type=Path, default=PLAN)
    p.add_argument("--report", type=Path, default=Path("reports/dr_data_coverage.json"))
    args = p.parse_args()
    result = audit(args.root, read(args.plan))
    dump(args.report, result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("history_coverage", "rolling_chart", "crosscheck", "gate", "decision")
            },
            ensure_ascii=False,
            indent=2,
        )
    )
