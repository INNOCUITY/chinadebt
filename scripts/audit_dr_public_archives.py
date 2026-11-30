"""离线核对公开 DR 候选档案的演示来源和口径；不准入或训练模型。"""

import argparse
import hashlib
import io
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

from ficc.data.dr_rates import parse_chart, rate_bp


def snapshot(path, digest):
    body = path.read_bytes()
    if hashlib.sha256(body).hexdigest() != digest:
        raise ValueError("candidate snapshot changed")
    return body


def paired_rows(frame, protected_start):
    """只有两个目标都存在才计数；长 Shibor 历史不延长 DR 覆盖。"""
    frame = frame.copy()
    dates = pd.to_datetime(frame.trade_date, format="%Y%m%d", errors="raise")
    if dates.isna().any():
        raise ValueError("missing candidate date")
    if dates.duplicated().any() or (dates >= pd.Timestamp(protected_start)).any():
        raise ValueError("duplicate or protected observation")
    for col in ("dr001_pct", "dr007_pct"):
        frame[col] = pd.to_numeric(frame[col], errors="raise")
        if np.isinf(frame[col]).any():
            raise ValueError("nonfinite candidate rate")
    return frame.loc[frame.dr001_pct.notna() & frame.dr007_pct.notna()].copy()


def demonstration_match(pairs):
    """独立重写冻结演示公式，绝不 import/exec 下载的外部代码。"""
    rng = np.random.default_rng(42)
    # 原演示先生成四组 78 月的宏观噪声，再生成 520 个工作日的两条 DR。
    for scale in (0.35, 0.25, 0.6, 0.2):
        rng.normal(0, scale, 78)
    t = np.arange(520)
    reference = pd.DataFrame(
        {
            "trade_date": pd.bdate_range("2024-01-02", periods=520).strftime("%Y%m%d"),
            "dr001_demo": 1.7 + 0.25 * np.sin(t / 18) + rng.normal(0, 0.04, 520),
            "dr007_demo": 1.9 + 0.28 * np.sin(t / 21) + rng.normal(0, 0.04, 520),
        }
    )
    joined = pairs.merge(reference, on="trade_date", how="inner", validate="one_to_one")
    error = np.maximum(
        abs(joined.dr001_pct - joined.dr001_demo),
        abs(joined.dr007_pct - joined.dr007_demo),
    )
    matched = error <= 1e-12
    return {
        "candidate_pairs": len(pairs),
        "overlap_with_demo_dates": len(joined),
        "both_values_match_demo": int(matched.sum()),
        "max_abs_difference_percentage_points": float(error.max()) if len(error) else None,
        "matching_rows_with_demo_source_label": int(
            (matched & joined.source.str.contains("演示", na=False)).sum()
        ),
        "matching_rows_with_official_adapter_label": int(
            (matched & joined.source.eq("中国货币网 / AKShare")).sum()
        ),
    }


def published_table(body, protected_start):
    soup = BeautifulSoup(body, "html.parser")
    table = soup.select_one("table")
    if table is None:
        raise ValueError("missing historical table")
    rows = table.select("tr")
    expected = ["统计期", "值", "发布日期", "来源 / 批次", "修订"]
    if (
        not rows
        or [c.get_text(" ", strip=True) for c in rows[0].find_all(["th", "td"])] != expected
    ):
        raise ValueError("historical table schema changed")
    records, seen = [], set()
    for row in rows[1:]:
        cells = [c.get_text(" ", strip=True) for c in row.find_all("td")]
        if len(cells) != 5 or not cells[1].endswith("%"):
            raise ValueError("invalid historical value or unit")
        day = date.fromisoformat(cells[0]).isoformat()
        if day in seen or day >= protected_start:
            raise ValueError("duplicate or protected observation")
        seen.add(day)
        value = rate_bp(cells[1].removesuffix("%").strip(), "percent")
        if value is None:
            raise ValueError("missing historical value")
        records.append(
            dict(
                date=day,
                rate_bp=value,
                displayed_release=cells[2],
                revision=cells[4],
            )
        )
    links = [a.get("href") for a in soup.find_all("a") if "主序列官方来源" in a.get_text()]
    if len(links) != 1:
        raise ValueError("ambiguous primary source link")
    return records, links[0]


def audit(root, plan):
    bodies = {s["cache"]: snapshot(root / s["cache"], s["sha256"]) for s in plan["sources"]}
    frame = pd.read_csv(io.BytesIO(bodies["liquidity.csv"]), dtype={"trade_date": str})
    pairs = paired_rows(frame, plan["protected_forward_start"])
    demo = demonstration_match(pairs)
    records, source_link = published_table(
        bodies["macrocuriosity.html"], plan["protected_forward_start"]
    )
    reference = plan["reference_chart"]
    chart = parse_chart(snapshot(Path(reference["path"]), reference["sha256"]))
    lookup = {r["date"]: r["rate_bp"] for r in chart if r["code"] == "DR007"}
    diffs = [abs(r["rate_bp"] - lookup[r["date"]]) for r in records if r["date"] in lookup]
    return {
        "as_of": plan["as_of"],
        "plan_sha256": hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
        "github_candidate": {
            "all_rows": len(frame),
            "all_rows_first": frame.trade_date.min(),
            "all_rows_last": frame.trade_date.max(),
            "paired_first": pairs.trade_date.min(),
            "paired_last": pairs.trade_date.max(),
            **demo,
            "admitted": False,
            "reason": "Both DR values match bundled synthetic demonstration series. Row-level source text does not prove per-field provenance; merge retains old non-null values while replacing the source label.",
        },
        "published_page": {
            "rows": len(records),
            "first": min(r["date"] for r in records),
            "last": max(r["date"] for r in records),
            "primary_source_link": source_link,
            "unknown_revision_rows": sum(r["revision"] == "未标记" for r in records),
            "overlap_with_official_dr_chart": len(diffs),
            "max_abs_difference_bp": max(diffs) if diffs else None,
            "differences_beyond_two_decimal_rounding": sum(d > 0.5 + 1e-9 for d in diffs),
            "admitted": False,
            "reason": "Source link is the FR/FDR fixing page, not proof of DR weighted identity. Displayed dates and unmarked revisions do not prove historical availability or no revisions.",
        },
        "browser_observations": plan["browser_observations"],
        "other_candidates": plan["other_candidates"],
        "sources": plan["sources"],
        "decision": {
            "new_admitted_historical_pairs": 0,
            "data_gate_passed": False,
            "prediction_frozen_or_run": False,
            "ppo_added": False,
            "forward_period_accessed": False,
            "alternative": "First consider an as-published contractual cash-flow risk calendar; any morning-fixing forecast is a separately audited target, not a DR substitute.",
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("datasets/dr-audit-followup-v1"))
    p.add_argument(
        "--plan", type=Path, default=Path("config/baselines/dr_public_archive_search.json")
    )
    p.add_argument("--report", type=Path, default=Path("reports/dr_public_archive_search.json"))
    args = p.parse_args()
    report = audit(args.root, json.loads(args.plan.read_text()))
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {k: report[k] for k in ("github_candidate", "published_page", "decision")},
            ensure_ascii=False,
            indent=2,
        )
    )
