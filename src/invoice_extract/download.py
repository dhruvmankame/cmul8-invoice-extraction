"""Download INV-CDIP PDFs and annotations while enforcing the frozen 200/150 split."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import requests
import urllib3
from invoice_extract.split import DEFAULT_MANIFEST, load_frozen_split


def download_pdf(doc_id: str, url: str, out_path: Path, session: requests.Session) -> dict:
    if out_path.exists() and out_path.stat().st_size > 100:
        return {"id": doc_id, "status": "cached", "bytes": out_path.stat().st_size}
    try:
        resp = session.get(url, timeout=30)
        if resp.status_code == 200 and resp.content[:4] == b"%PDF":
            out_path.write_bytes(resp.content)
            return {"id": doc_id, "status": "downloaded", "bytes": len(resp.content)}
        return {"id": doc_id, "status": "error", "http_status": resp.status_code}
    except Exception as exc:
        return {"id": doc_id, "status": "error", "error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download INV-CDIP PDFs for a frozen split.")
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=Path("data/pdfs"))
    parser.add_argument("--limit", type=int, default=0, help="Optional limit for quick smoke tests.")
    parser.add_argument("--delay", type=float, default=0.15, help="Polite delay between requests (s).")
    parser.add_argument("--insecure", action="store_true", help="Skip TLS verification if UCSF cert is expired.")
    args = parser.parse_args()

    split = load_frozen_split(args.manifest)
    doc_ids = list(split.ids_for(args.split))
    if args.limit > 0:
        doc_ids = doc_ids[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "cmul8-invoice-extraction/0.1 (research)"})
    if args.insecure:
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        session.verify = False

    summary = {"split": args.split, "manifest_sha256": split.manifest_sha256, "downloaded": 0, "cached": 0, "errors": []}
    for doc_id in doc_ids:
        doc = split.documents_by_id[doc_id]
        s3_url = f"https://ucsf-idl-dataset.s3.amazonaws.com/{doc_id[0]}/{doc_id[1]}/{doc_id[2]}/{doc_id[3]}/{doc_id}/{doc_id}.pdf"
        res = download_pdf(doc_id, s3_url, args.out_dir / f"{doc_id}.pdf", session)
        if res["status"] in ("downloaded", "cached"):
            summary[res["status"]] += 1
        else:
            summary["errors"].append(res)
        if res["status"] == "downloaded" and args.delay > 0:
            time.sleep(args.delay)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
