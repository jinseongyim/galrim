"""Collect one edition of the Korean index and write it to data/.

Needs GENRANK_API_KEY.  Run:  python -I collect.py [--limit N] [--lang ko]

Call budget per full run (contest-registered: 1000/day, 10000/month):
    /runs        1
    /models      1
    /categories  1          (limit=1000 covers all 561)
    matrix       one per category with >= 2 brands
So a full Korean edition is roughly 560 calls, which fits one day.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")

from galrim.client import GenRankClient, RateLimited


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="ko", choices=["ko", "en", "ja"])
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after N categories (0 = all)")
    ap.add_argument("--rows", type=int, default=50,
                    help="entities per matrix, 1-50")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    out = Path(args.out) / args.lang
    out.mkdir(parents=True, exist_ok=True)
    cli = GenRankClient(cache_dir=Path("cache") / args.lang, language=args.lang)

    runs = cli.runs()
    completed = [r for r in runs.get("runs", [])
                 if r.get("status") == "completed"]
    if not completed:
        print("no completed run yet for language=" + args.lang)
        print(json.dumps(runs, ensure_ascii=False)[:600])
        return 2
    edition = completed[0]
    print(f"edition: {edition.get('week') or edition.get('id')}  "
          f"status={edition.get('status')}")

    models = cli.models()
    by_id = {m["model_id"]: m for m in models.get("models", [])}
    print(f"surfaces: {len(by_id)}  " + ", ".join(
        f"{m['name']}(web={m.get('web_search')})" for m in by_id.values()))

    cats = cli.categories(limit=1000).get("categories", [])
    usable = [c for c in cats if (c.get("brands") or 0) >= 2]
    print(f"categories: {len(cats)} total, {len(usable)} with 2+ brands")
    if args.limit:
        usable = usable[:args.limit]

    mats, failed = {}, []
    t0 = time.time()
    for i, c in enumerate(usable, 1):
        key = c["key"]
        try:
            mats[key] = cli.matrix(key, limit=args.rows)
        except RateLimited as e:
            print(f"  stopped at {i}/{len(usable)}: {e}")
            break
        except Exception as e:                       # one bad category
            failed.append((key, str(e)[:120]))
            continue
        if i % 25 == 0 or i == len(usable):
            el = time.time() - t0
            print(f"  {i}/{len(usable)}  calls={cli.calls} "
                  f"cached={cli.cache_hits}  {el:,.0f}s")

    payload = {
        "language": args.lang,
        "edition": edition,
        "models": models,
        "categories": cats,
        "matrices": mats,
        "failed": failed,
        "collected_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source": "GenRank.com",
        "source_url": "https://www.genrank.com",
    }
    week = (edition.get("week") or "latest").replace("/", "-")
    dest = out / f"{week}.json"
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(dest)
    print(f"\nwrote {dest}  ({dest.stat().st_size:,} bytes)")
    print(f"api calls this run: {cli.calls}   served from cache: "
          f"{cli.cache_hits}   failed categories: {len(failed)}")
    for k, m in failed[:5]:
        print(f"  ! {k}: {m}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
