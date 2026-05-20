import argparse
import os
import re
import time
from pathlib import Path

import requests

DOCS_DIR = Path("docs")


def _safe_name(url):
    name = re.sub(r"[^a-zA-Z0-9._-]+", "_", url)
    return name[:120].strip("_") + ".txt"


def fetch_urls(urls):
    DOCS_DIR.mkdir(exist_ok=True)
    out = []
    for url in urls:
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
        except Exception as e:
            print(f"  skip {url} ({e})")
            continue
        path = DOCS_DIR / _safe_name(url)
        path.write_text(r.text, encoding="utf-8")
        out.append(path)
        print(f"  saved {path.name}")
        time.sleep(0.3)
    return out


PRESETS = {
    "ollama": [
        "https://raw.githubusercontent.com/ollama/ollama/main/README.md",
        "https://raw.githubusercontent.com/ollama/ollama/main/docs/api.md",
        "https://raw.githubusercontent.com/ollama/ollama/main/docs/modelfile.md",
        "https://raw.githubusercontent.com/ollama/ollama/main/docs/faq.md",
    ],
    "langchain": [
        "https://python.langchain.com/docs/introduction/",
        "https://python.langchain.com/docs/concepts/",
        "https://python.langchain.com/docs/concepts/agents/",
        "https://python.langchain.com/docs/concepts/rag/",
    ],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=PRESETS.keys(), help="fetch a curated set")
    p.add_argument("--urls", nargs="*", help="custom URLs to fetch")
    p.add_argument("--file", help="text file with one URL per line")
    args = p.parse_args()

    urls = []
    if args.preset:
        urls.extend(PRESETS[args.preset])
    if args.urls:
        urls.extend(args.urls)
    if args.file:
        with open(args.file) as f:
            urls.extend(line.strip() for line in f if line.strip())

    if not urls:
        p.error("provide --preset, --urls, or --file")

    print(f"fetching {len(urls)} URLs into {DOCS_DIR}/")
    saved = fetch_urls(urls)
    print(f"\ndone — {len(saved)} files saved")
    print("next: python app.py --rebuild-index")


if __name__ == "__main__":
    main()
