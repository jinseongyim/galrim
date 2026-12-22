"""Layer 2 and 3: pull per-question results and work out why surfaces differ.

Layer 2 asks, for the latest completed week, which pairs of surfaces read the
same sources and which gave the same answer.  Layer 3 takes a smaller set of
questions back through several weeks and asks whether a gap between surfaces
is bigger than the week-to-week wobble.

Run:  python -I collect_questions.py --lang ko --questions 300 --deep 20 --weeks 8
Writes data/<lang>/questions-<week>.json, which report.py folds into the page.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")

from galrim.client import GenRankClient, RateLimited
from galrim.questions import parse_question, why_split, noise_vs_signal


def pick_questions(cli, limit: int) -> list[dict]:
    """Questions from the categories that have something to disagree about."""
    cats = cli.categories(limit=1000).get("categories", [])
    out, seen = [], set()
    for c in cats:
        key = c.get("key")
        if not key:
            continue
        try:
            qs = cli.get(f"/categories/{key}/questions").get("questions", [])
        except RateLimited:
            raise
        except Exception as e:                       # one bad category, not the run
            print(f"  ! {key}: {e}")
            continue
        for q in qs:
            slug = q.get("slug")
            if slug and slug not in seen and q.get("status") == "active":
                seen.add(slug)
                out.append({"slug": slug, "category": key,
                            "text": q.get("text", "")})
            if len(out) >= limit:
                return out
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="ko")
    ap.add_argument("--questions", type=int, default=300,
                    help="questions to read for layer 2 (one call each)")
    ap.add_argument("--deep", type=int, default=20,
                    help="questions to follow back through weeks for layer 3")
    ap.add_argument("--weeks", type=int, default=8)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()

    cli = GenRankClient(language=a.lang)
    runs = cli.runs().get("runs", [])
    done = [r for r in runs if r.get("status") == "completed"]
    if not done:
        print("no completed edition yet")
        return 1
    week = done[0].get("week_start")
    print(f"edition {week}  language {a.lang}")

    picked = pick_questions(cli, a.questions)
    print(f"questions picked: {len(picked)}")

    # --- layer 2 -----------------------------------------------------------
    pairs, tagged, counts, dropped, failed = [], [], Counter(), [], 0
    src_sum = ans_sum = 0.0
    read = 0
    try:
        for i, q in enumerate(picked, 1):
            payload = cli.get(f"/questions/{q['slug']}/results")
            answers, meta = parse_question(payload)
            failed += sum(1 for x in answers if not x.usable)
            r = why_split(answers)
            read += 1
            dropped += [(q["slug"],) + d for d in r.get("dropped", [])]
            for pr in r.get("pairs", []):
                counts[pr["quadrant"]] += 1
                src_sum += pr["source_overlap"]
                ans_sum += pr["answer_overlap"]
                pairs.append(pr)
                tagged.append((q["slug"], pr))
            if i % 25 == 0:
                print(f"  {i}/{len(picked)}  pairs so far {len(pairs)}")
    except RateLimited as e:
        print(f"  rate limit after {read} questions: {e} -- keeping what we have")

    n = len(pairs) or 1
    why = {"counts": dict(counts), "n_pairs": len(pairs),
           "n_questions": read, "n_failed": failed,
           "n_dropped": len(dropped),
           "mean_source_overlap": round(src_sum / n, 4),
           "mean_answer_overlap": round(ans_sum / n, 4)}

    # --- layer 3 -----------------------------------------------------------
    # Follow the questions whose surfaces actually disagreed -- a question
    # everyone answers the same way has no gap to test for wobble.
    disagree = Counter()
    for slug, pr in tagged:
        if pr["quadrant"] != "agree":
            disagree[slug] += 1
    deep_slugs = [s for s, _ in disagree.most_common(a.deep)] or \
                 [q["slug"] for q in picked[:a.deep]]
    tests, deep_read = [], 0
    try:
        for slug in deep_slugs:
            weeks: dict[str, list] = {}
            for payload in _weekly(cli, slug, a.weeks):
                answers, meta = parse_question(payload)
                if answers:
                    weeks[meta.get("week_start") or str(len(weeks))] = answers
                deep_read += 1
            brands = Counter(b for ws in weeks.values()
                             for x in ws if x.usable for b in x.brands)
            if not brands or len(weeks) < 2:
                continue
            brand, _ = brands.most_common(1)[0]
            t = noise_vs_signal(weeks, brand)
            t["question"] = slug
            t["brand"] = brand
            tests.append(t)
    except RateLimited as e:
        print(f"  rate limit in layer 3 after {deep_read} calls: {e}")

    real = [t for t in tests if str(t.get("verdict", "")).startswith("real")]
    print(f"\nlayer 2: {len(pairs)} pairs over {read} questions")
    for k, v in counts.most_common():
        print(f"  {v:5d}  {k}")
    print(f"layer 3: {len(tests)} questions tested, {len(real)} came out real")

    out = Path(a.out) / a.lang
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"questions-{week}.json"
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({
        "source": "GenRank.com", "language": a.lang, "week": week,
        "why": why, "tests": tests,
        "dropped": dropped[:200],
    }, ensure_ascii=False), encoding="utf-8")
    tmp.replace(dest)
    print(f"wrote {dest}  ({dest.stat().st_size:,} bytes)")
    return 0


def _weekly(cli, slug: str, weeks: int):
    """Yield a question's results for the last `weeks` completed weeks."""
    first = cli.get(f"/questions/{slug}/results")
    yield first
    start = first.get("week_start")
    if not start:
        return
    from datetime import date, timedelta
    try:
        d = date.fromisoformat(start)
    except ValueError:
        return
    for k in range(1, weeks):
        w = (d - timedelta(weeks=k)).isoformat()
        try:
            yield cli.get(f"/questions/{slug}/results", week=w)
        except RateLimited:
            raise
        except Exception:
            continue                      # that week was not measured


if __name__ == "__main__":
    raise SystemExit(main())
