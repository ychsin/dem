#!/usr/bin/env python3
"""Download & update Taiwan Triangulation Points from 全國三角點 (TWTRIPT.gpx)."""

from __future__ import annotations

import argparse
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; dem-renderer/0.1)"}
DEFAULT_FOLDER_URL = (
    "https://drive.google.com/drive/folders/"
    "0B249cunLpzrufmlkbV9RTGtwRUFmZnFlX2g2TVRCd0xrQ3dlZ2NkZDN0Zk5FMnNUUmQ1RHM"
    "?resourcekey=0-stMsh3pB54Sulbtue0xt2A"
)
FALLBACK_GPX_ID = "0B249cunLpzruM2FadHR2a3ZhQ2c"
FALLBACK_GPX_RK = "0--zLKifM0KV1tzgn7sZC4MQ"
UPDATE_DOC_URL = (
    "https://docs.google.com/document/d/1kDtPcsUqqawQceDO-FQHkNiH6nliI6F1GkTorv5rFb4/export?format=txt"
)

STATUS_MAP = {
    "Ｖ": ("V", "尚存"), "V": ("V", "尚存"),
    "Ｘ": ("X", "遺失"), "X": ("X", "遺失"),
    "？": ("?", "未知"), "?": ("?", "未知"),
    "＝": ("=", "聯測/另點"), "=": ("=", "聯測/另點"),
}


def resolve_gpx_download_url(folder_url: str = DEFAULT_FOLDER_URL, timeout: int = 15) -> str:
    fid, rk = FALLBACK_GPX_ID, FALLBACK_GPX_RK
    try:
        html = requests.get(folder_url, timeout=timeout, headers=HTTP_HEADERS).text
        m_id = re.search(r'data-id="([A-Za-z0-9_-]{15,})"[^>]*>[^<]*TWTRIPT\.gpx', html)
        if m_id:
            fid = m_id.group(1)
        rks = [
            x
            for m in re.finditer(re.escape(fid), html)
            for x in re.findall(r"0-[A-Za-z0-9_-]{18,30}", html[max(0, m.start() - 200) : m.end() + 600])
            if x != "0-stMsh3pB54Sulbtue0xt2A"
        ]
        if rks:
            rk = rks[0]
    except Exception:
        pass
    url = f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"
    return f"{url}&resourcekey={rk}" if rk else url


def fetch_source_update_date(timeout: int = 10) -> str:
    try:
        txt = requests.get(UPDATE_DOC_URL, timeout=timeout, headers=HTTP_HEADERS).text
        m = re.search(r"TWTRIPT\.gpx\s+([0-9\-]+)", txt)
        return m.group(1) if m else ""
    except Exception:
        return ""


def _classify_grade(raw_name: str, type_part: str) -> Tuple[int, str, str]:
    t = type_part.strip()
    m_num = re.match(r"^([^\s]+)\s+(.+)$", t)
    base_type = m_num.group(1) if m_num else t
    number = m_num.group(2).strip() if m_num else ""
    if "一等三角點" in t or raw_name.startswith("①"):
        return 1, "一等三角點", number
    if "二等三角點" in t or raw_name.startswith("②"):
        return 2, "二等三角點", number
    if "三等三角點" in t or raw_name.startswith("③"):
        return 3, "三等三角點", number
    if "森林" in t or raw_name.startswith("[森]"):
        return 5, base_type or "森林三角點", number
    if "圖根" in t or "補點" in t or raw_name.startswith(("[圖]", "[省圖補]", "[無名]")):
        return 4, base_type or "圖根點", number
    return 6, base_type or "其他基石", number


def parse_twtript_gpx(raw_xml: bytes) -> List[Dict[str, Any]]:
    """Parse TWTRIPT.gpx bytes into deduplicated, structured WGS84 triangulation point dicts."""
    root = ET.fromstring(raw_xml)
    ns_uri = root.tag.split("}")[0].lstrip("{") if "}" in root.tag else ""
    ns = {"g": ns_uri} if ns_uri else {}
    wpts = root.findall("g:wpt", ns) if ns else root.findall("wpt")

    def get_text(elem: ET.Element, tag: str) -> str:
        c = elem.find(f"g:{tag}", ns) if ns else elem.find(tag)
        return c.text.strip() if c is not None and c.text else ""

    points: List[Dict[str, Any]] = []
    seen: set[Tuple[str, float, float, str]] = set()

    for w in wpts:
        try:
            lat, lon = float(w.attrib["lat"]), float(w.attrib["lon"])
        except Exception:
            continue
        if not (21.0 <= lat <= 26.5 and 118.0 <= lon <= 123.5):
            continue

        raw_name = get_text(w, "name")
        ele_str = get_text(w, "ele")
        desc = get_text(w, "desc")
        try:
            elev: Optional[float] = round(float(ele_str), 2) if ele_str else None
        except ValueError:
            elev = None

        parts = [p.strip() for p in desc.split("/")]
        name_part = parts[0] if parts else raw_name
        name = re.sub(r"\s*-\s*[0-9.\-]+\s*m\s*$", "", name_part).strip() or raw_name
        type_part = parts[1] if len(parts) > 1 else ""
        stone_type = parts[2] if len(parts) > 2 else ""
        status_raw = parts[3] if len(parts) > 3 else ""

        m_st = re.search(r"[（(]([^）)]+)[）)]", status_raw)
        st_char = m_st.group(1).strip() if m_st else ""
        status_code, status_label = STATUS_MAP.get(st_char, ("?", "未知"))
        grade, grade_label, number = _classify_grade(raw_name, type_part)

        dedup_key = (name, round(lat, 5), round(lon, 5), grade_label)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        points.append({
            "name": name, "grade": grade, "grade_label": grade_label,
            "number": number, "stone_type": stone_type,
            "status_code": status_code, "status": status_label,
            "map_name": "", "lat": round(lat, 7), "lon": round(lon, 7), "elev": elev,
        })

    points.sort(
        key=lambda x: (
            x["grade"],
            0 if x["status_code"] == "V" else 1,
            -(x["elev"] if x["elev"] is not None else -9999.0),
        )
    )
    return points


def main() -> None:
    p = argparse.ArgumentParser(description="Download/update Taiwan triangulation points from TWTRIPT.gpx.")
    p.add_argument("--output", type=str, default="data/triangulation/taiwan_triangulation.json")
    p.add_argument("--local-gpx", type=str, default=None, help="Parse a local TWTRIPT.gpx instead of downloading")
    p.add_argument("--timeout", type=int, default=40)
    args = p.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.local_gpx:
        raw = Path(args.local_gpx).read_bytes()
        src_url = str(Path(args.local_gpx).resolve())
        src_date = ""
    else:
        src_date = fetch_source_update_date()
        src_url = resolve_gpx_download_url()
        print(f"[Download] TWTRIPT.gpx (source date: {src_date or 'unknown'})...", flush=True)
        resp = requests.get(src_url, timeout=args.timeout, headers=HTTP_HEADERS)
        resp.raise_for_status()
        raw = resp.content
        print(f"  downloaded {len(raw) / 1e6:.2f} MB", flush=True)

    points = parse_twtript_gpx(raw)
    by_grade = Counter(p["grade"] for p in points)
    by_status = Counter(p["status"] for p in points)
    print(f"  parsed {len(points)} unique points | by grade: {dict(sorted(by_grade.items()))} | status: {dict(by_status)}")

    payload = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "source": "全國三角點 (TWTRIPT.gpx)",
        "source_date": src_date,
        "source_url": src_url,
        "crs": "EPSG:4326",
        "count": len(points),
        "grade_counts": {str(k): v for k, v in sorted(by_grade.items())},
        "points": points,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Done] Saved {len(points)} triangulation points to {out_path}")


if __name__ == "__main__":
    main()
