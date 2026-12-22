"""Sanity checks for the galrim metrics, on synthetic matrices.

Run: python -I test_metrics.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, ".")

from galrim.metrics import (parse_matrix, galrim_index, surface_distances,
                            web_search_split, best_split)

SURFACES = [
    {"model_id": "wa", "name": "Web A", "role": "scored", "weight": 0.2},
    {"model_id": "wb", "name": "Web B", "role": "scored", "weight": 0.2},
    {"model_id": "wc", "name": "Web C", "role": "scored", "weight": 0.2},
    {"model_id": "na", "name": "NoWeb A", "role": "scored", "weight": 0.2},
    {"model_id": "nb", "name": "NoWeb B", "role": "scored", "weight": 0.2},
]
MODELS = {"wa": {"web_search": True},  "wb": {"web_search": True},
          "wc": {"web_search": True},  "na": {"web_search": False},
          "nb": {"web_search": False}}
TRIALS = 100


def mk(rows):
    """rows: list of (name, mentions_per_surface_dict)"""
    out = []
    for name, per in rows:
        cells = [{"model_id": s["model_id"], "trials": TRIALS,
                  "mentions": per[s["model_id"]]} for s in SURFACES]
        out.append({"id": name, "slug": name, "name": name, "rank": 1,
                    "cells": cells,
                    "total": {"trials": TRIALS * len(SURFACES),
                              "mentions": sum(per.values())}})
    return {"surfaces": SURFACES, "rows": out,
            "category": {"key": "t"}, "window": {}}


def run(title, payload):
    surf, rows, _ = parse_matrix(payload, MODELS)
    g = galrim_index(rows)
    d = surface_distances(surf, rows)
    w = web_search_split(surf, d)
    print(f"\n=== {title} ===")
    for r in rows:
        print(f"  {r.name:<10} spread={r.spread:6.2f}p  "
              f"loudest={r.loudest} quietest={r.quietest}")
    print(f"  galrim = {g:.2f} p")
    print("  pair distances: " +
          ", ".join(f"{a}-{b}:{v:.1f}" for (a, b), v in sorted(d.items())))
    def f(x): return "n/a" if x is None else f"{x:.2f}"
    ws, bs = w["web_search"], w["best"]
    print(f"  web-search split: within={f(ws['within'])} "
          f"across={f(ws['across'])} gap={f(ws['gap'])}")
    print(f"  best of {bs['n_splits']} splits: gap={f(bs['gap'])}  "
          f"{bs['camp_a']} | {bs['camp_b']}")
    print(f"  verdict: {w['verdict']}")
    return g, d, w


fails = []
def check(label, cond):
    print(("  PASS  " if cond else "  FAIL  ") + label)
    if not cond:
        fails.append(label)

# 1. total agreement -> spread 0, galrim 0
g, d, w = run("1. every AI names it equally often",
              mk([("lego", dict(wa=60, wb=60, wc=60, na=60, nb=60)),
                  ("duplo", dict(wa=20, wb=20, wc=20, na=20, nb=20))]))
check("galrim == 0 when all surfaces match", abs(g) < 1e-9)
check("all pair distances == 0", all(abs(v) < 1e-9 for v in d.values()))
check("no camp gap when nobody disagrees", abs(w["web_search"]["gap"]) < 1e-9)
check("verdict says nothing is explained",
      w["verdict"] == "no split explains anything")

# 2. one surface always names it, the rest never -> spread 100
g, d, w = run("2. one AI always names it, the others never",
              mk([("onlywa", dict(wa=100, wb=0, wc=0, na=0, nb=0))]))
check("spread hits 100 points at the extreme", abs(g - 100.0) < 1e-9)

# 3. the two camps split cleanly
g, d, w = run("3. web-search camp says A, the others say B",
              mk([("brandA", dict(wa=90, wb=90, wc=90, na=10, nb=10)),
                  ("brandB", dict(wa=10, wb=10, wc=10, na=90, nb=90))]))
check("camps found: across > within",
      w["web_search"]["across"] > w["web_search"]["within"])
check("gap is positive when web search predicts the answer",
      w["web_search"]["gap"] > 50)
check("no other split beats the true one",
      w["verdict"] == "web search is the strongest line")

# 4. noise that is NOT aligned with the camps -> gap near zero
g, d, w = run("4. AIs disagree, but not along the web-search line",
              mk([("x", dict(wa=90, wb=10, wc=90, na=10, nb=90)),
                  ("y", dict(wa=10, wb=90, wc=10, na=90, nb=10))]))
check("galrim is large even though camps do not explain it", g > 50)
check("the web-search split is rejected when it is not the cause",
      w["web_search"]["gap"] <= 0 and w["verdict"] == "web search is not the line")
check("the split that does explain it is found and named",
      w["best"]["gap"] > 50 and
      sorted(w["best"]["camp_a"] + w["best"]["camp_b"]) ==
      ["NoWeb A", "NoWeb B", "Web A", "Web B", "Web C"] and
      {frozenset(w["best"]["camp_a"]), frozenset(w["best"]["camp_b"])} ==
      {frozenset(["Web A", "Web C", "NoWeb B"]),
       frozenset(["Web B", "NoWeb A"])})

# 5. weighting: a loud brand that agrees should outweigh a rare one
g_quiet, _, _ = run("5a. the disagreement sits on a brand nobody names",
                    mk([("big", dict(wa=80, wb=80, wc=80, na=80, nb=80)),
                        ("tiny", dict(wa=5, wb=0, wc=0, na=0, nb=0))]))
g_loud, _, _ = run("5b. the same disagreement sits on the leader",
                   mk([("big", dict(wa=85, wb=80, wc=80, na=80, nb=80)),
                       ("tiny", dict(wa=0, wb=0, wc=0, na=0, nb=0))]))
check("mentions weighting keeps a one-off brand from dominating",
      g_quiet < g_loud)

# 6. a surface with trials == 0 must be dropped, not read as 0%
pay = mk([("b", dict(wa=50, wb=50, wc=50, na=50, nb=50))])
pay["rows"][0]["cells"][4]["trials"] = 0
pay["rows"][0]["cells"][4]["mentions"] = 0
surf, rows, _ = parse_matrix(pay, MODELS)
print("\n=== 6. a surface that measured nothing ===")
print(f"  shares kept: {len(rows[0].share)} of 5   spread={rows[0].spread:.2f}p")
check("an unmeasured surface is dropped, not counted as zero",
      len(rows[0].share) == 4 and abs(rows[0].spread) < 1e-9)

# 7 --------------------------------------------------------------------
# GenRank picks every surface because it searches the web, so the web-search
# hypothesis has no control group in the real data.  That must read as a
# rejected hypothesis, not as an unknown.
ALL_WEB = {k: {"web_search": True} for k in MODELS}
pay = mk([("x", dict(wa=90, wb=85, wc=88, na=10, nb=15)),
          ("y", dict(wa=10, wb=15, wc=12, na=90, nb=85))])
surf, rows, _ = parse_matrix(pay, ALL_WEB)
d = surface_distances(surf, rows)
w = web_search_split(surf, d)
print("\n=== 7. every surface searches the web (no control group) ===")
print(f"  web gap={w['web_search']['gap']}  best gap={w['best']['gap']:.2f}")
print(f"  verdict: {w['verdict']}")
print(f"  best camps: {w['best']['camp_a']} | {w['best']['camp_b']}")
check("a one-sided hypothesis is rejected, not reported as unknown",
      w["verdict"] == "web search is not the line")
check("the split that does explain it is still found and named",
      sorted(w["best"]["camp_a"]) in (["Web A", "Web B", "Web C"],
                                      ["NoWeb A", "NoWeb B"]))

print("\n" + "=" * 52)
print("FAILED: " + "; ".join(fails) if fails else "all checks passed")
sys.exit(1 if fails else 0)
