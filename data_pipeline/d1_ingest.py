"""
d1_ingest.py - Stream open-license Vietnamese text sources into a unified JSONL
with full provenance metadata (source, license, url, crawl_date) for Datasheet.
"""
import json
import os
from datetime import datetime, timezone
from typing import Dict, Iterator, Optional

from datasets import load_dataset


def stream_viwiki(max_bytes: Optional[int] = None) -> Iterator[Dict]:
    ds = load_dataset("wikimedia/wikipedia", "20231101.vi", split="train", streaming=True)
    total_bytes = 0
    for idx, row in enumerate(ds):
        text = (row.get("title", "") + "\n\n" + row.get("text", "")).strip()
        if not text:
            continue
        rec = {
            "doc_id": f"viwiki_{idx:08d}",
            "text": text,
            "source": "wikimedia/wikipedia:20231101.vi",
            "license": "CC-BY-SA-4.0",
            "url": row.get("url", ""),
            "crawl_date": "2023-11-01",
        }
        total_bytes += len(text.encode("utf-8"))
        yield rec
        if max_bytes is not None and total_bytes >= max_bytes:
            break


def stream_fineweb2_vi(max_bytes: int = 550 * 1024 * 1024) -> Iterator[Dict]:
    """Stream a capped slice of FineWeb-2 Vietnamese to guarantee >= 1GB total."""
    ds = load_dataset("HuggingFaceFW/fineweb-2", name="vie_Latn", split="train", streaming=True)
    total_bytes = 0
    for idx, row in enumerate(ds):
        text = (row.get("text") or "").strip()
        if not text:
            continue
        rec = {
            "doc_id": f"fineweb2vi_{idx:08d}",
            "text": text,
            "source": "HuggingFaceFW/fineweb-2:vie_Latn",
            "license": "ODC-BY-1.0",
            "url": row.get("url", ""),
            "crawl_date": str(row.get("date", "2024-01-01"))[:10],
        }
        total_bytes += len(text.encode("utf-8"))
        yield rec
        if total_bytes >= max_bytes:
            break


def stream_local_jsonl(
    path: str,
    prefix: str,
    source_name: str,
    license_name: str,
    default_crawl_date: Optional[str] = None,
) -> Iterator[Dict]:
    """Ingest local dumps (e.g., viwikisource XML-extracted JSONL or VBPL legal docs)."""
    if not os.path.exists(path):
        return
    crawl_date = default_crawl_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            row = json.loads(line)
            text = (row.get("text") or "").strip()
            if not text:
                continue
            yield {
                "doc_id": row.get("doc_id", f"{prefix}_{idx:08d}"),
                "text": text,
                "source": row.get("source", source_name),
                "license": row.get("license", license_name),
                "url": row.get("url", ""),
                "crawl_date": row.get("crawl_date", crawl_date),
            }


def build_raw_corpus(
    output_path: str,
    fineweb_target_mb: int = 550,
    legal_jsonl_path: Optional[str] = None,
    wikisource_jsonl_path: Optional[str] = None,
) -> Dict[str, Dict[str, int]]:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    stats: Dict[str, Dict[str, int]] = {}

    streams = [stream_viwiki()]
    if legal_jsonl_path:
        streams.append(
            stream_local_jsonl(
                legal_jsonl_path,
                prefix="vilegal",
                source_name="vbpl.vn/vietnamese-legal-corpus",
                license_name="Public-Domain-VN-IP-Art15",
            )
        )
    if wikisource_jsonl_path:
        streams.append(
            stream_local_jsonl(
                wikisource_jsonl_path,
                prefix="viwikisource",
                source_name="wikimedia/viwikisource",
                license_name="CC-BY-SA-4.0",
            )
        )
    streams.append(stream_fineweb2_vi(max_bytes=fineweb_target_mb * 1024 * 1024))

    with open(output_path, "w", encoding="utf-8") as out:
        for stream in streams:
            for rec in stream:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                src = rec["source"]
                if src not in stats:
                    stats[src] = {"docs": 0, "bytes": 0}
                stats[src]["docs"] += 1
                stats[src]["bytes"] += len(rec["text"].encode("utf-8"))

    return stats


if __name__ == "__main__":
    # Example invocation (uncomment on Colab/Kaggle to download >= 1.5GB raw):
    # summary = build_raw_corpus("project-10-data/01_raw_corpus.jsonl", fineweb_target_mb=550)
    # print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("d1_ingest.py ready.")