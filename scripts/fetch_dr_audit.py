"""限定公开 DR 来源审计：保存空/拒绝响应，不绕过验证，不请求保留前瞻行情。"""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import requests
from fetch_funding_announcements import dump

PLAN = Path("config/baselines/dr_data_audit.json")


def capture(root: Path, source: dict, last_capture_date: str) -> bytes:
    path = root / source["cache"]
    url = source["url"]
    params = source.get("params")
    if urlparse(url).hostname not in {"www.chinamoney.com.cn", "www.cfets-nex.com.cn"}:
        raise ValueError("unregistered public DR source")
    meta_path = path.with_suffix(path.suffix + ".meta.json")
    if path.exists() and meta_path.exists():
        body, meta = path.read_bytes(), json.loads(meta_path.read_text())
        if (
            meta["url"] != url
            or meta.get("params") != params
            or hashlib.sha256(body).hexdigest() != meta["sha256"]
        ):
            raise ValueError("cached response identity differs")
        return body
    if datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat() > last_capture_date:
        raise ValueError("frozen capture date exceeded; do not fetch rolling forward data")
    path.parent.mkdir(parents=True, exist_ok=True)
    # 不对访问拒绝或验证页改身份重试；拒绝也属于需要保留的审计结果。
    response = requests.request(
        source.get("method", "GET"),
        url,
        data=params if source.get("method") == "POST" else None,
        params=params if source.get("method", "GET") == "GET" else None,
        timeout=25,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    body = response.content
    path.write_bytes(body)
    dump(
        meta_path,
        dict(
            url=url,
            params=params,
            http_status=response.status_code,
            retrieved_at=datetime.now(UTC).isoformat(),
            sha256=hashlib.sha256(body).hexdigest(),
            content_type=response.headers.get("Content-Type"),
        ),
    )
    return body


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("datasets/dr-audit-v1"))
    p.add_argument("--plan", type=Path, default=PLAN)
    args = p.parse_args()
    plan = json.loads(args.plan.read_text())
    for source in plan["sources"]:
        capture(args.root, source, plan["last_capture_date"])
    print("Public source snapshots verified; no model run or data admission implied.")
