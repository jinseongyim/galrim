"""Turn a collected edition into the galrim findings.

Run:  python -I report.py data/ko/<week>.json
Writes site/data.json for the page and prints the headline numbers.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")

from galrim.metrics import (parse_matrix, galrim_index, surface_distances,
                            web_search_split)


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    src = Path(sys.argv[1])
    blob = json.loads(src.read_text(encoding="utf-8"))
    by_id = {m["model_id"]: m for m in blob["models"].get("models", [])}

    cats, all_pairs = [], {}
    for key, payload in blob["matrices"].items():
        surf, rows, meta = parse_matrix(payload, by_id)
        rows = [r for r in rows if len(r.share) >= 2]
        if len(rows) < 2:
            continue
        d = surface_distances(surf, rows)
        for pair, v in d.items():
            all_pairs.setdefault(pair, []).append(v)
        cats.append({
            "key": key,
            "name": meta["category"].get("name_ko") or key,
            "galrim": round(galrim_index(rows), 3),
            "brands": len(rows),
            "window": meta["window"],
            "max_trials": meta.get("max_trials"),
            "top": [{"name": r.name, "spread": round(r.spread, 2),
                     "loudest": by_id.get(r.loudest, {}).get("name", r.loudest),
                     "quietest": by_id.get(r.quietest, {}).get(
                         "name", r.quietest)}
                    for r in sorted(rows, key=lambda x: -x.spread)[:5]],
        })

    if not cats:
        print("no category had two comparable surfaces")
        return 1
    cats.sort(key=lambda c: -c["galrim"])

    # One distance matrix for the whole index: mean over categories.
    surf, _, _ = parse_matrix(next(iter(blob["matrices"].values())), by_id)
    pooled = {p: sum(v) / len(v) for p, v in all_pairs.items()}
    split = web_search_split(surf, pooled)

    print(f"categories measured: {len(cats)}")
    print(f"galrim: median {sorted(c['galrim'] for c in cats)[len(cats)//2]:.2f}p"
          f"  min {cats[-1]['galrim']:.2f}p  max {cats[0]['galrim']:.2f}p\n")
    print("most divided:")
    for c in cats[:8]:
        print(f"  {c['galrim']:6.2f}p  {c['name']}  ({c['brands']} brands)")
    print("\nmost agreed:")
    for c in cats[-5:]:
        print(f"  {c['galrim']:6.2f}p  {c['name']}  ({c['brands']} brands)")

    name = {s.model_id: s.name for s in surf}
    print("\npooled surface distances (points):")
    for (a, b), v in sorted(pooled.items(), key=lambda kv: -kv[1]):
        print(f"  {v:6.2f}  {name.get(a,a)} <-> {name.get(b,b)}")

    ws, bs = split["web_search"], split["best"]
    def f(x): return "n/a" if x is None else f"{x:.2f}"
    print(f"\nweb-search split  within={f(ws['within'])} "
          f"across={f(ws['across'])} gap={f(ws['gap'])}"
          f"  ({ws['n_within']} within / {ws['n_across']} across pairs)")
    print(f"best of {bs['n_splits']} splits  gap={f(bs['gap'])}")
    print(f"  {bs['camp_a']}  |  {bs['camp_b']}")
    print(f"VERDICT: {split['verdict']}")

    # The page needs the measurement floor and, when the question-level run
    # has happened, layers 2 and 3.  Those come from collect_questions.py;
    # without them the page simply leaves those sections empty.
    floors = [c["max_trials"] for c in cats if c.get("max_trials")]
    floor = (100.0 / max(floors)) if floors else None
    extra = {}
    qfile = src.parent / f"questions-{blob['edition'].get('week_start','')}.json"
    if qfile.exists():
        q = json.loads(qfile.read_text(encoding="utf-8"))
        extra["why"] = q.get("why")
        tests = q.get("tests") or []
        real = [t for t in tests
                if str(t.get("verdict", "")).startswith("real")]
        # Show the strongest tested question, and say how many were tested.
        if tests:
            best = min(tests, key=lambda t: (t.get("p_value") is None,
                                             t.get("p_value", 1.0)))
            extra["test"] = dict(best, n_tested=len(tests), n_real=len(real))
        print(f"\nlayer 3: {len(real)} of {len(tests)} questions came out real")
    else:
        print(f"\n(no {qfile.name}: run collect_questions.py for layers 2 and 3)")

    site = Path("site")
    site.mkdir(exist_ok=True)
    dest = site / "data.json"
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({
        "source": "GenRank.com", "source_url": "https://www.genrank.com",
        "language": blob["language"], "edition": blob["edition"],
        "resolution_points": round(floor, 4) if floor else None,
        "sample_note": (
            "\uac00\uc7a5 \ub9ce\uc774 \uce21\uc815\ub41c \uce74\ud14c\uace0\ub9ac\uc5d0\uc11c AI \ud558\ub098\ub2f9 "
            f"{max(floors)}\ud68c \uc2dc\ud589 \u00b7 \ucc3d "
            f"{blob['edition'].get('weeks', 4)}\uc8fc"
            if floors else None),
        "surfaces": [s.__dict__ for s in surf],
        "categories": cats, "split": split, **extra,
        "pooled_distances": [{"a": name.get(a, a), "b": name.get(b, b),
                              "points": round(v, 3)}
                             for (a, b), v in sorted(pooled.items())],
    }, ensure_ascii=False), encoding="utf-8")
    tmp.replace(dest)
    print(f"\nwrote {dest}  ({dest.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
