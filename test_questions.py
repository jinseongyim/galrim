"""Sanity checks for the layer-2 and layer-3 metrics, on synthetic answers.

Run: python -I test_questions.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, ".")

from galrim.questions import parse_question, why_split, noise_vs_signal, Answer

fails = []
def check(label, cond):
    print(("  PASS  " if cond else "  FAIL  ") + label)
    if not cond:
        fails.append(label)


def mk(resps, week="2026-12-06"):
    """resps: list of (model, brands, domains, status)"""
    return {"question": {"slug": "q", "text": "t"}, "week_start": week,
            "methodology_version": "v7.1",
            "models": [{"model_id": m} for m, _, _, _ in resps],
            "responses": [
                {"model_id": m, "week_start": week, "status": st,
                 "entities": [{"id": b} for b in bs],
                 "citations": [{"domain": d} for d in ds]}
                for m, bs, ds, st in resps]}


print("\n=== layer 2: why do they differ ===")

# same sources, different answers -> the models judged differently
p = mk([("a", ["lego", "duplo"], ["namu.wiki", "blog.naver.com"], "ok"),
        ("b", ["hasbro", "mattel"], ["namu.wiki", "blog.naver.com"], "ok")])
ans, meta = parse_question(p)
r = why_split(ans)
print(f"  source={r['mean_source_overlap']} answer={r['mean_answer_overlap']}"
      f"  -> {r['pairs'][0]['quadrant']}")
check("same sources + different answers is named as a judgement difference",
      r["pairs"][0]["quadrant"] == "same sources, different answers")

# different sources, same answer -> the fact holds up
p = mk([("a", ["lego"], ["namu.wiki"], "ok"),
        ("b", ["lego"], ["brunch.co.kr"], "ok")])
r = why_split(parse_question(p)[0])
print(f"  source={r['mean_source_overlap']} answer={r['mean_answer_overlap']}"
      f"  -> {r['pairs'][0]['quadrant']}")
check("different sources + same answer is named as a robust fact",
      r["pairs"][0]["quadrant"] == "different sources, same answer")

# nothing shared at all
p = mk([("a", ["lego"], ["namu.wiki"], "ok"),
        ("b", ["mattel"], ["brunch.co.kr"], "ok")])
r = why_split(parse_question(p)[0])
check("nothing shared is named as a search difference",
      r["pairs"][0]["quadrant"] == "different sources, different answers")

# a failed call must not become 'named nothing'
p = mk([("a", ["lego"], ["namu.wiki"], "ok"),
        ("b", ["lego"], ["namu.wiki"], "ok"),
        ("c", [], [], "failed")])
r = why_split(parse_question(p)[0])
print(f"  usable={r['n_usable']} failed={r['n_failed']} pairs={len(r['pairs'])}"
      f" counts={ {k:v for k,v in r['counts'].items() if v} }")
check("a failed call is dropped, not read as a disagreement",
      r["n_usable"] == 2 and r["n_failed"] == 1 and len(r["pairs"]) == 1
      and r["pairs"][0]["quadrant"] == "agree")

# a surface that cited nothing cannot be scored on sources
p = mk([("a", ["lego"], [], "ok"),
        ("b", ["lego"], [], "ok")])
r = why_split(parse_question(p)[0])
print(f"  pairs={len(r['pairs'])} dropped={r['dropped']}")
check("two surfaces with no citations are dropped, not scored as agreeing",
      len(r["pairs"]) == 0 and len(r["dropped"]) == 1)


print("\n=== layer 3: is the gap real, or just wobble ===")

def wk(data):
    """data: {week: [(model, named_brand_bool, status)]}"""
    return {w: [Answer(model_id=m, week=w, status=st,
                       brands=frozenset(["X"]) if named else frozenset())
                for m, named, st in rows]
            for w, rows in data.items()}

# one surface always names it, the other never -> stable gap, no wobble
d = wk({f"w{i}": [("a", True, "ok"), ("b", False, "ok")] for i in range(6)})
r = noise_vs_signal(d, "X")
print(f"  signal={r['signal']} spread={r.get('spread')} wobble={r['wobble']} p={r['p_value']}"
      f"\n  {r['verdict']}")
check("a stable gap reads as real", r["verdict"].startswith("real"))

# both surfaces flip around at random, out of step -> wobble, no real gap
flips = [(True, False), (False, True), (True, True), (False, False),
         (True, False), (False, True)]
d = wk({f"w{i}": [("a", x, "ok"), ("b", y, "ok")]
        for i, (x, y) in enumerate(flips)})
r = noise_vs_signal(d, "X")
print(f"  signal={r['signal']} spread={r.get('spread')} wobble={r['wobble']} p={r['p_value']}"
      f"\n  {r['verdict']}")
check("pure flipping is not reported as a real difference",
      r["verdict"].startswith("wobble"))

# the world changes: both move together -> that must NOT count as noise
d = wk({f"w{i}": [("a", i >= 3, "ok"), ("b", i >= 3, "ok")] for i in range(6)})
r = noise_vs_signal(d, "X")
print(f"  signal={r['signal']} wobble={r['wobble']}  shift={r['common_shift']}"
      f"\n  {r['verdict']}")
check("a change every surface made together is removed from the wobble",
      r["wobble"] == 0.0 and r["signal"] == 0.0
      and r["verdict"] == "no gap at all")

# one surface steady, the other flips -> gap exists but so does wobble
d = wk({f"w{i}": [("a", True, "ok"), ("b", i % 2 == 0, "ok")]
        for i in range(6)})
r = noise_vs_signal(d, "X")
print(f"  signal={r['signal']} spread={r.get('spread')} wobble={r['wobble']} p={r['p_value']}"
      f"\n  {r['verdict']}")
check("a half-flipping surface gives wobble above zero", r["wobble"] > 0)
check("a 50/50 flip against a steady surface is not called real",
      not r["verdict"].startswith("real"))

# too few weeks to say anything
d = wk({"w0": [("a", True, "ok"), ("b", False, "ok")]})
r = noise_vs_signal(d, "X")
print(f"  {r['verdict']}  (weeks={r['weeks']} surfaces={r['surfaces']})")
check("one week is refused instead of answered", r["signal"] is None)

print("\n" + "=" * 52)
print("FAILED: " + "; ".join(fails) if fails else "all checks passed")
sys.exit(1 if fails else 0)
