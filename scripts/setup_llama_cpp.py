"""Tải llama-server.exe (llama.cpp CPU build) cho OCR Surya.

Chạy:
    uv run python scripts/setup_llama_cpp.py --dest tools/llama
Sau đó đặt RAGCORE_LLAMA_SERVER=<dest>\\llama-server.exe trong .env
"""

import argparse
import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASES_URL = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
TAG_URL = "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{tag}"
ASSET_HINT = "bin-win-cpu-x64.zip"


def _get_json(url: str) -> dict[str, object]:
    request = urllib.request.Request(url, headers={"User-Agent": "vietsmart-rag-setup"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def _pick_asset(release: dict[str, object]) -> tuple[str, str]:
    assets = release.get("assets")
    if not isinstance(assets, list):
        raise SystemExit("Release không có asset nào")
    for asset in assets:
        if not isinstance(asset, dict):
            continue
        name = str(asset.get("name", ""))
        if name.endswith(ASSET_HINT):
            return name, str(asset.get("browser_download_url"))
    names = [str(asset.get("name")) for asset in assets if isinstance(asset, dict)]
    raise SystemExit(f"Không thấy {ASSET_HINT}. Có: {', '.join(names[:10])}")


def _latest_with_asset() -> tuple[str, str]:
    """Bản 'latest' có thể chỉ có nightly-tag.txt; quét các release gần nhất."""
    releases = _get_json(RELEASES_URL)
    if not isinstance(releases, list):
        raise SystemExit("GitHub API trả dữ liệu lạ")
    for release in releases:
        if not isinstance(release, dict):
            continue
        try:
            name, asset_url = _pick_asset(release)
        except SystemExit:
            continue
        print(f"Dùng release {release.get('tag_name')}")
        return name, asset_url
    raise SystemExit(f"Không release nào có {ASSET_HINT}")


def _download(url: str, target: Path) -> None:
    print(f"Tải {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "vietsmart-rag-setup"})
    with urllib.request.urlopen(request, timeout=300) as response, target.open("wb") as handle:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while chunk := response.read(1 << 20):
            handle.write(chunk)
            done += len(chunk)
            if total:
                print(f"  {done * 100 // total}%", end="\r", flush=True)
    print()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Tải llama-server.exe cho Surya OCR.")
    parser.add_argument("--dest", type=Path, default=ROOT / "tools" / "llama")
    parser.add_argument("--tag", help="tag cụ thể, mặc định bản release mới nhất")
    parser.add_argument("--force", action="store_true", help="tải lại dù đã có")
    args = parser.parse_args()

    binary = args.dest / "llama-server.exe"
    if binary.exists() and not args.force:
        print(f"Đã có: {binary}\nĐặt RAGCORE_LLAMA_SERVER={binary}")
        return

    if args.tag:
        name, asset_url = _pick_asset(_get_json(TAG_URL.format(tag=args.tag)))
    else:
        name, asset_url = _latest_with_asset()
    args.dest.mkdir(parents=True, exist_ok=True)
    archive = args.dest / name
    if not archive.exists() or args.force:
        _download(asset_url, archive)
    if not archive.exists():
        raise SystemExit(f"Không thấy archive: {archive}")

    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(args.dest)
    if not binary.exists():
        found = list(args.dest.rglob("llama-server.exe"))
        if not found:
            raise SystemExit("Giải nén xong nhưng không thấy llama-server.exe")
        binary = found[0]
    os.environ["RAGCORE_LLAMA_SERVER"] = str(binary)
    print(f"OK: {binary}\nThêm vào .env:\nRAGCORE_LLAMA_SERVER={binary}")


if __name__ == "__main__":
    main()
