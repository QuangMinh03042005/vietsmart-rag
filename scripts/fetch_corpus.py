"""Tải corpus công khai cho eval retrieval (Wikipedia + URL manifest).

Chạy:
    uv run python scripts/fetch_corpus.py --limit 100
    uv run python scripts/fetch_corpus.py --urls sources.json

Ghi file vào data/raw/corpus/<domain>/ và manifest.json (url, license, sha256).
"""

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "data" / "raw" / "corpus"
MANIFEST = CORPUS_DIR / "manifest.json"
WIKI_API = "https://vi.wikipedia.org/api/rest_v1/page/html/{title}"
USER_AGENT = "vietsmart-rag-eval/0.1 (personal research)"

WIKI_TITLES: list[tuple[str, str]] = [
    ("Trí tuệ nhân tạo", "cong-nghe"),
    ("Học máy", "cong-nghe"),
    ("Mạng nơ-ron nhân tạo", "cong-nghe"),
    ("Xử lý ngôn ngữ tự nhiên", "cong-nghe"),
    ("Thị giác máy tính", "cong-nghe"),
    ("Dữ liệu lớn", "cong-nghe"),
    ("Điện toán đám mây", "cong-nghe"),
    ("Blockchain", "cong-nghe"),
    ("An ninh mạng", "cong-nghe"),
    ("Python (ngôn ngữ lập trình)", "cong-nghe"),
    ("Cơ sở dữ liệu", "cong-nghe"),
    ("Thuật toán", "cong-nghe"),
    ("Khoa học máy tính", "cong-nghe"),
    ("Máy học", "cong-nghe"),
    ("Học sâu", "cong-nghe"),
    ("Trí tuệ nhân tạo tạo sinh", "cong-nghe"),
    ("Hiến pháp Việt Nam", "phap-luat"),
    ("Bộ luật Dân sự Việt Nam", "phap-luat"),
    ("Luật Doanh nghiệp", "phap-luat"),
    ("Luật Đất đai", "phap-luat"),
    ("Luật Lao động", "phap-luat"),
    ("Luật Giáo dục", "phap-luat"),
    ("Tòa án nhân dân", "phap-luat"),
    ("Quốc hội Việt Nam", "phap-luat"),
    ("Chính phủ Việt Nam", "phap-luat"),
    ("Hợp đồng", "phap-luat"),
    ("Kinh tế Việt Nam", "kinh-te"),
    ("Lạm phát", "kinh-te"),
    ("Tổng sản phẩm nội địa", "kinh-te"),
    ("Chứng khoán", "kinh-te"),
    ("Ngân hàng", "kinh-te"),
    ("Thuế", "kinh-te"),
    ("Bảo hiểm", "kinh-te"),
    ("Bệnh tiểu đường", "y-te"),
    ("Tăng huyết áp", "y-te"),
    ("Vắc-xin", "y-te"),
    ("COVID-19", "y-te"),
    ("Giáo dục Việt Nam", "giao-duc"),
    ("Đại học Quốc gia Thành phố Hồ Chí Minh", "giao-duc"),
    ("Năng lượng mặt trời", "ky-thuat"),
    ("Biến đổi khí hậu", "ky-thuat"),
    ("Giao thông Việt Nam", "ky-thuat"),
    ("Nông nghiệp Việt Nam", "nong-nghiep"),
    ("Thành phố Hồ Chí Minh", "dia-phuong"),
]


def _get(url: str, attempts: int = 4) -> bytes:
    """Tải URL, lùi thời gian khi bị 429/5xx (Wikipedia giới hạn tần suất)."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code != 429 and exc.code < 500:
                raise
            if attempt == attempts:
                raise
            time.sleep(2 * attempt)
    raise RuntimeError(f"không tải được {url}")


def _save(data: bytes, domain: str, slug: str, suffix: str) -> dict[str, str]:
    folder = CORPUS_DIR / domain
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{slug}{suffix}"
    target.write_bytes(data)
    return {
        "path": str(target.relative_to(ROOT)).replace("\\", "/"),
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": str(len(data)),
        "domain": domain,
    }


def _wiki(limit: int, entries: list[dict[str, str]], skip: set[str] | None = None) -> None:
    saved = 0
    for title, topic in WIKI_TITLES:
        if saved >= limit:
            break
        if skip and title in skip:
            continue
        url = WIKI_API.format(title=urllib.parse.quote(title.replace(" ", "_")))
        try:
            data = _get(url)
            slug = re.sub(r'[\\/:*?"<>|]', "-", title).strip()
            item = _save(data, topic, slug, ".html")
        except Exception as exc:  # nguồn công khai có thể 404
            print(f"Bỏ qua {title}: {exc}", flush=True)
            continue
        entries.append({**item, "url": url, "title": title, "license": "CC BY-SA 4.0"})
        saved += 1
        print(f"wiki: {title} ({len(data)} bytes)", flush=True)
        time.sleep(1.2)


def _urls(path: Path, entries: list[dict[str, str]]) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    for item in payload:
        url = str(item["url"])
        domain = str(item.get("domain", "khac"))
        suffix = Path(urllib.parse.urlparse(url).path).suffix or ".pdf"
        raw_title = str(item.get("title", "")).strip()
        if raw_title:
            # tên file = tiêu đề văn bản để ingest lấy luôn làm document.title
            slug = re.sub(r'[\\/:*?"<>|]', "-", raw_title).strip()[:100]
        else:
            slug = (
                Path(urllib.parse.urlparse(url).path).stem
                or hashlib.sha256(url.encode()).hexdigest()[:12]
            )
        data = _get(url)
        entry = _save(data, domain, slug, suffix)
        entries.append(
            {
                **entry,
                "url": url,
                "title": raw_title,
                "license": item.get("license", "unknown"),
            }
        )
        print(f"url: {url} ({len(data)} bytes)", flush=True)
        time.sleep(0.3)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Tải corpus eval công khai.")
    parser.add_argument("--limit", type=int, default=len(WIKI_TITLES), help="số bài Wikipedia")
    parser.add_argument(
        "--urls", type=Path, help="JSON [{url, domain, license}] cho PDF/nguồn khác"
    )
    args = parser.parse_args()

    entries = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else []
    known = {entry["url"] for entry in entries}
    new_entries: list[dict[str, str]] = []
    _wiki(args.limit, new_entries, skip={str(entry.get("title", "")) for entry in entries})
    if args.urls:
        _urls(args.urls, new_entries)

    for entry in new_entries:
        if entry["url"] not in known:
            entries.append(entry)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Tổng {len(entries)} tài liệu → {MANIFEST}")


if __name__ == "__main__":
    main()
