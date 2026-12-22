"""Question-level metrics: why the AIs differ, and whether it is real.

Layer 2 -- where the disagreement comes from.  One /questions/{slug}/results
response carries, for each surface, both the brands it named and the pages it
cited.  Comparing those two separately splits one number into a cause:

    sources alike, answers alike      they agree
    sources alike, answers differ     same reading, different judgement
    sources differ, answers alike     different reading, same conclusion
    sources differ, answers differ    they never read the same thing

Layer 3 -- whether it is real.  The same question can be pulled for earlier
weeks (`week=`), so a surface's own week-to-week swing is a repeat measurement.
Comparing that swing against the between-surface gap says whether "the AIs
disagree" is a finding or just the wobble the index documents in its own
limits section (methodology 5.2).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from statistics import mean, pstdev


@dataclass
class Answer:
    """One surface's response to one question in one week."""
    model_id: str
    week: str
    status: str                       # ok | empty | failed
    brands: frozenset[str] = frozenset()
    domains: frozenset[str] = frozenset()
    route: str = ""

    @property
    def usable(self) -> bool:
        # A failed call is missing data, not a surface that named nothing.
        # Counting it as an empty answer invents a disagreement.
        return self.status == "ok"


def parse_question(payload: dict) -> tuple[list[Answer], dict]:
    """Read one /questions/{slug}/results response."""
    out: list[Answer] = []
    for r in payload.get("responses", []):
        out.append(Answer(
            model_id=r.get("model_id", ""),
            week=r.get("week_start") or payload.get("week_start", ""),
            status=r.get("status", "ok"),
            brands=frozenset(e.get("id") or e.get("slug", "")
                             for e in (r.get("entities") or [])
                             if e.get("id") or e.get("slug")),
            domains=frozenset((c.get("domain") or "").lower()
                              for c in (r.get("citations") or [])
                              if c.get("domain")),
            route=r.get("route", ""),
        ))
    meta = {
        "slug": payload.get("question", {}).get("slug", ""),
        "text": payload.get("question", {}).get("text", ""),
        "week": payload.get("week_start", ""),
        "methodology_version": payload.get("methodology_version", ""),
        "models": {m["model_id"]: m for m in payload.get("models", [])},
    }
    return out, meta


def jaccard(a: frozenset[str], b: frozenset[str]) -> float | None:
    """Overlap of two sets, 0..1.  None when both are empty.

    Two surfaces that cited nothing are not 'in perfect agreement about
    sources' -- there is nothing to agree about, so the pair is dropped
    rather than scored 1.0.
    """
    if not a and not b:
        return None
    return len(a & b) / len(a | b)


# Both overlaps run 0..1; 0.5 splits each axis at "half the set is shared".
QUADRANT = {
    (True, True): "agree",
    (True, False): "same sources, different answers",
    (False, True): "different sources, same answer",
    (False, False): "different sources, different answers",
}


def why_split(answers: list[Answer], threshold: float = 0.5) -> dict:
    """Layer 2: classify every surface pair of one question."""
    ok = [a for a in answers if a.usable]
    pairs, dropped = [], []
    for x, y in combinations(ok, 2):
        s = jaccard(x.domains, y.domains)
        e = jaccard(x.brands, y.brands)
        if s is None or e is None:
            dropped.append((x.model_id, y.model_id,
                            "no citations" if s is None else "no brands"))
            continue
        pairs.append({
            "a": x.model_id, "b": y.model_id,
            "source_overlap": round(s, 4), "answer_overlap": round(e, 4),
            "quadrant": QUADRANT[(s >= threshold, e >= threshold)],
        })
    counts: dict[str, int] = {q: 0 for q in QUADRANT.values()}
    for p in pairs:
        counts[p["quadrant"]] += 1
    return {
        "pairs": pairs, "counts": counts,
        "dropped": dropped,
        "n_usable": len(ok), "n_failed": len(answers) - len(ok),
        "mean_source_overlap": (round(mean(p["source_overlap"] for p in pairs), 4)
                                if pairs else None),
        "mean_answer_overlap": (round(mean(p["answer_overlap"] for p in pairs), 4)
                                if pairs else None),
    }


def noise_vs_signal(weeks: dict[str, list[Answer]], brand: str,
                    rounds: int = 2000, seed: int = 20261223) -> dict:
    """Layer 3: is the between-surface gap bigger than the week-to-week wobble?

    `weeks` maps a week start to that week's answers for one question.  For one
    brand, each surface gives a 0/1 series over the weeks.

    The comparison is a permutation test, not a ratio of two summary numbers.
    An earlier version divided the mean pairwise gap by the standard deviation
    of the residuals and called a ratio above 1 real; those two are not on the
    same scale -- two surfaces that merely flip independently already produce a
    ratio near 1.13, so pure wobble passed as a finding.

    Instead:
      spread  standard deviation of the surfaces' own averages over the weeks.
      null    the same statistic after shuffling the surface labels inside each
              week, which destroys any systematic difference between surfaces
              while keeping each week's mix of answers exactly as observed.
      p       share of shuffles whose statistic reaches the observed one.
      signal  mean |p(a,w) - p(b,w)|, reported for the reader; it is NOT the
              test statistic, because label shuffling leaves it unchanged.

    Reported alongside: `wobble`, the spread of each surface's own week-to-week
    movement once the part every surface made together is removed (a real
    change in the world moves them all; the leftover is the wobble).  It is
    descriptive -- the verdict comes from p.
    """
    import random
    from itertools import combinations as _comb

    order = sorted(weeks)
    series: dict[str, dict[str, float]] = {}
    for w in order:
        for a in weeks[w]:
            if a.usable:
                series.setdefault(a.model_id, {})[w] = (
                    100.0 if brand in a.brands else 0.0)

    series = {m: v for m, v in series.items() if len(v) >= 2}
    if len(series) < 2:
        return {"signal": None, "wobble": None, "p_value": None,
                "verdict": "not enough weeks", "weeks": len(order),
                "surfaces": len(series)}

    shared = [w for w in order if all(w in v for v in series.values())]
    if len(shared) < 2:
        return {"signal": None, "wobble": None, "p_value": None,
                "verdict": "no shared weeks", "weeks": len(order),
                "surfaces": len(series)}

    models = sorted(series)

    def spread(cols: dict[str, list[float]]) -> float:
        """Spread of the surfaces' own averages -- the test statistic.

        The mean pairwise gap cannot be used here: shuffling the surface
        labels inside a week leaves each week's multiset of answers alone,
        so every pairwise gap is unchanged and the test can never reject.
        The spread of the per-surface averages does move: shuffling mixes
        the columns, so a surface that always names the brand stops being
        that surface and the averages collapse toward each other.
        """
        avgs = [sum(cols[m]) / len(shared) for m in models]
        mu = sum(avgs) / len(avgs)
        return (sum((a - mu) ** 2 for a in avgs) / len(avgs)) ** 0.5

    cols = {m: [series[m][w] for w in shared] for m in models}
    spread_obs = spread(cols)
    # Reported for the reader, not tested: the typical gap between two
    # surfaces in one week, in percentage points.
    gaps = []
    for wi in range(len(shared)):
        vals = [cols[m][wi] for m in models]
        gaps += [abs(a - b) for a, b in _comb(vals, 2)]
    signal = sum(gaps) / len(gaps) if gaps else 0.0

    # Wobble, for the reader: residual spread after the common shift.
    grand = sum(sum(c) for c in cols.values()) / (len(models) * len(shared))
    common = [sum(cols[m][wi] for m in models) / len(models) - grand
              for wi in range(len(shared))]
    resid = []
    for m in models:
        own = sum(cols[m]) / len(shared)
        resid += [cols[m][wi] - own - common[wi] for wi in range(len(shared))]
    mr = sum(resid) / len(resid)
    wobble = (sum((x - mr) ** 2 for x in resid) / len(resid)) ** 0.5

    # No surface sits apart from the others: nothing to test.
    if spread_obs <= 1e-12:
        return {"signal": round(signal, 3), "spread": 0.0,
                "wobble": round(wobble, 3), "p_value": None,
                "verdict": ("no gap at all" if signal == 0.0 else
                            "wobble: the surfaces average out the same"),
                "weeks": len(shared), "surfaces": len(models),
                "common_shift": {w: round(c, 2)
                                 for w, c in zip(shared, common)}}

    rng = random.Random(seed)
    hits = 0
    for _ in range(rounds):
        shuf = {m: [] for m in models}
        for wi in range(len(shared)):
            col = [cols[m][wi] for m in models]
            rng.shuffle(col)
            for m, v in zip(models, col):
                shuf[m].append(v)
        if spread(shuf) >= spread_obs - 1e-12:
            hits += 1
    p_value = (hits + 1) / (rounds + 1)

    if p_value <= 0.05:
        verdict = "real: the surfaces differ by more than the wobble explains"
    else:
        verdict = "wobble: shuffling the surfaces reproduces this gap"
    return {
        "signal": round(signal, 3), "spread": round(spread_obs, 3),
        "wobble": round(wobble, 3),
        "p_value": round(p_value, 4), "rounds": rounds,
        "verdict": verdict, "weeks": len(shared), "surfaces": len(models),
        "common_shift": {w: round(c, 2) for w, c in zip(shared, common)},
    }
