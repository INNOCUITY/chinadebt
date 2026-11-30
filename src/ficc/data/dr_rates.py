"""DR 日加权数据的严格契约；不替换为收盘利率、FDR 或前日值。"""

from __future__ import annotations

import csv
import io
import math
from datetime import date
from decimal import Decimal, InvalidOperation

import pandas as pd

CODES = ("DR001", "DR007")


def rate_bp(value, unit: str) -> float | None:
    """单位由来源契约明确指定，不根据数值大小猜测；缺失不变成零。"""
    if unit not in {"percent", "fraction"}:
        raise ValueError("explicit rate unit required")
    if value is None or str(value).strip() in {"", "--", "—"}:
        return None
    if isinstance(value, bool):
        raise ValueError("invalid rate")
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("invalid rate") from exc
    if not number.is_finite():
        raise ValueError("nonfinite rate")
    converted = float(number * (100 if unit == "percent" else 10000))
    if not math.isfinite(converted):
        raise ValueError("rate conversion overflow")
    return converted


def parse_bulletin(payload: dict, requested_date: str) -> list[dict]:
    """空响应保留缺失；实际业务日期、两个 DR 品种和日加权字段必须匹配。"""
    date.fromisoformat(requested_date)
    if str(payload["head"]["rep_code"]) != "200":
        raise ValueError("source application error")
    if payload["data"]["lastDate"] != requested_date:
        raise ValueError("returned business date differs from request")
    records = payload["records"]
    if not isinstance(records, list):
        raise ValueError("invalid record container")
    if not records:
        return []
    selected = {}
    for record in records:
        code = record["instrmntCd"]
        if code not in CODES:
            continue
        if code in selected:
            raise ValueError("duplicate DR instrument")
        value = rate_bp(record.get("wghtdAvgRepoRate"), "percent")
        if value is None:
            raise ValueError("missing daily weighted rate")
        debt = rate_bp(record.get("wghtdAvgRepoDebtRate"), "percent")
        if debt is not None and abs(debt - value) > 1e-9:
            raise ValueError("DR weighted fields disagree")
        selected[code] = dict(
            date=requested_date,
            code=code,
            rate_bp=value,
            close_bp=rate_bp(record.get("clsngRepoRate"), "percent"),
            observation_kind="daily_weighted",
            published_at=None,
            publication_status="current_schedule_only_not_historical_timestamp",
        )
    if set(selected) != set(CODES):
        raise ValueError("missing DR001/DR007 pair; other repo codes are not substitutes")
    return [selected[c] for c in CODES]


def parse_chart(body: bytes) -> list[dict]:
    """列位置取自官方 prr-chart 页面；这是当前滚动快照，非历史 vintage。"""
    records, seen = [], set()
    for cells in csv.reader(io.StringIO(body.decode("utf-8-sig"))):
        if not cells:
            continue
        if len(cells) != 9:
            raise ValueError("unrecognized official chart schema")
        day = date.fromisoformat(cells[0]).isoformat()
        if day in seen:
            raise ValueError("duplicate chart date")
        seen.add(day)
        for code, column in zip(CODES, (6, 7), strict=True):
            records.append(
                dict(
                    date=day,
                    code=code,
                    rate_bp=rate_bp(cells[column], "percent"),
                    observation_kind="chart_snapshot",
                    published_at=None,
                )
            )
    return sorted(records, key=lambda r: (r["date"], r["code"]))


def coverage(records: list[dict], expected_dates: list[str]) -> dict:
    """期待日期来自独立日历，不能由有数据的日期缩短；不填充目标。"""
    if len(expected_dates) != len(set(expected_dates)) or expected_dates != sorted(expected_dates):
        raise ValueError("invalid independent calendar")
    values = {}
    for record in records:
        key = (record["date"], record["code"])
        if record["code"] not in CODES or key in values:
            raise ValueError("unexpected or duplicate target key")
        value = record["rate_bp"]
        if value is not None and not Decimal(str(value)).is_finite():
            raise ValueError("nonfinite target")
        values[key] = value
    observed = {c: sum(values.get((d, c)) is not None for d in expected_dates) for c in CODES}
    complete = sum(all(values.get((d, c)) is not None for c in CODES) for d in expected_dates)
    return dict(
        expected_dates=len(expected_dates),
        observed=observed,
        complete_pairs=complete,
        missing_pairs=len(expected_dates) - complete,
        complete=bool(expected_dates) and complete == len(expected_dates),
    )


def asof_rates(records: list[dict], cutoff: str) -> list[dict]:
    """只有带来源可用时点的版本才能进入历史输入；请求时钟不充当发布时间。"""
    deadline = pd.Timestamp(cutoff)
    if pd.isna(deadline) or deadline.tz is None:
        raise ValueError("cutoff requires timezone")
    result, seen = {}, set()
    for record in records:
        day = date.fromisoformat(record["date"])
        if record["code"] not in CODES:
            raise ValueError("unexpected rate instrument")
        value = record["rate_bp"]
        if isinstance(value, bool) or value is None or not math.isfinite(float(value)):
            raise ValueError("invalid normalized rate")
        available = record.get("available_at")
        if available is None:
            raise ValueError("verified availability required")
        stamp = pd.Timestamp(available)
        if pd.isna(stamp) or stamp.tz is None:
            raise ValueError("availability requires timezone")
        if stamp.tz_convert("Asia/Shanghai").date() < day:
            raise ValueError("daily observation predates its business date")
        if stamp > deadline:
            continue
        key = (record["date"], record["code"])
        vintage = (*key, stamp)
        if vintage in seen:
            raise ValueError("ambiguous duplicate vintage")
        seen.add(vintage)
        if key not in result or stamp > pd.Timestamp(result[key]["available_at"]):
            result[key] = record
    return [result[k] for k in sorted(result)]


def admission(
    history: dict,
    *,
    units_verified: bool,
    historical_availability_verified: bool,
    revision_handling_verified: bool,
) -> dict:
    """不把几个近日报价对上误判成多年时点数据准入。"""
    checks = dict(
        history_complete=history["complete"],
        units_verified=units_verified,
        historical_availability_verified=historical_availability_verified,
        revision_handling_verified=revision_handling_verified,
    )
    return dict(
        checks=checks, passed=all(checks.values()), failed=[k for k, v in checks.items() if not v]
    )
