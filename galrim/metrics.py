"""Galrim metrics: how far apart the AI answers are.

Every number here is computed FROM GenRank.com data, not copied from it.
The index itself publishes a ranking; galrim publishes a disagreement.

  p(b, s) = mentions / trials            share of answers on surface s
                                         that named brand b
            (trials is the category's answers measured on that surface
             and is identical for every row, so the shares are
             directly comparable across brands.)

  spread(b)   = max_s p(b,s) - min_s p(b,s)
  galrim(k)   = mentions-weighted mean of spread(b) over the rows
  dist(s1,s2) = mean_b |p(b,s1) - p(b,s2)|          in percentage points
"""
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean


@dataclass
class Surface:
    model_id: str
    name: str
    role: str
    weight: float
    web_search: bool | None = None
    provider: str = ""
    collection: str = ""

    @property
    def scored(self) -> bool:
        return self.role == "scored"


@dataclass
class Row:
    entity_id: str
    slug: str
    name: str
    rank: int | None
    mentions: int
    trials: int
    share: dict[str, float] = field(default_factory=dict)   # model_id -> 0..1

    @property
    def spread(self) -> float:
        """Widest gap between two surfaces, in percentage points."""
        if len(self.share) < 2:
            return 0.0
        v = list(self.share.values())
        return (max(v) - min(v)) * 100.0

    @property
    def loudest(self) -> str:
        return max(self.share, key=self.share.get) if self.share else ""

    @property
    def quietest(self) -> str:
        return min(self.share, key=self.share.get) if self.share else ""


def parse_matrix(payload: dict, models: dict[str, dict] | None = None
                 ) -> tuple[list[Surface], list[Row], dict]:
    """Turn one /categories/{key}/matrix response into surfaces and rows."""
    models = models or {}
    surfaces: list[Surface] = []
    for s in payload.get("surfaces", []):
        m = models.get(s["model_id"], {})
        surfaces.append(Surface(
            model_id=s["model_id"],
            name=s.get("name", s["model_id"]),
            role=s.get("role", "scored"),
            weight=float(s.get("weight") or 0.0),
            web_search=m.get("web_search"),
            provider=m.get("provider", ""),
            collection=m.get("collection", ""),
        ))

    rows: list[Row] = []
    for r in payload.get("rows", []):
        total = r.get("total") or {}
        row = Row(
            entity_id=r.get("id", ""),
            slug=r.get("slug", ""),
            name=r.get("name", ""),
            rank=r.get("rank"),
            mentions=int(total.get("mentions") or 0),
            trials=int(total.get("trials") or 0),
        )
        for c in r.get("cells", []):
            tr = int(c.get("trials") or 0)
            if tr <= 0:
                continue                       # surface not measured here
            row.share[c["model_id"]] = int(c.get("mentions") or 0) / tr
        rows.append(row)

    # The largest trial count any surface ran here fixes the finest
    # difference the data can show: one mention out of that many.  A spread
    # below it is a rounding artefact, not a disagreement.
    trials = [int(c.get("trials") or 0)
              for r in payload.get("rows", []) for c in r.get("cells", [])]
    max_trials = max(trials) if trials else 0
    meta = {
        "category": payload.get("category", {}),
        "window": payload.get("window", {}),
        "max_trials": max_trials,
        "resolution_points": (100.0 / max_trials) if max_trials else None,
    }
    return surfaces, rows, meta


def galrim_index(rows: list[Row]) -> float:
    """Mentions-weighted mean spread for a category, in percentage points.

    Weighting by mentions keeps a brand that one AI named once from
    dominating the score of a category where the leaders all agree.
    """
    usable = [r for r in rows if len(r.share) >= 2]
    if not usable:
        return 0.0
    wsum = sum(r.mentions for r in usable)
    if wsum <= 0:
        return mean(r.spread for r in usable)
    return sum(r.spread * r.mentions for r in usable) / wsum


def surface_distances(surfaces: list[Surface], rows: list[Row]
                      ) -> dict[tuple[str, str], float]:
    """Mean absolute gap between each pair of surfaces, in points."""
    ids = [s.model_id for s in surfaces]
    out: dict[tuple[str, str], float] = {}
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            gaps = [abs(r.share[a] - r.share[b]) * 100.0
                    for r in rows if a in r.share and b in r.share]
            if gaps:
                out[(a, b)] = mean(gaps)
    return out


def split_gap(surfaces: list[Surface], dists: dict[tuple[str, str], float],
              camp: dict[str, bool]) -> dict:
    """How well one split of the surfaces explains the disagreement.

    `camp` puts every surface on one side or the other.  A pair is
    `within` when both surfaces share a side and `across` when they do
    not.  The gap is the mean across-distance minus the mean
    within-distance, each taken over its own pairs -- averaging the two
    camp means instead would let a camp holding a single pair outvote a
    camp holding six.

    gap >  0 : this split is a line the AIs divide along
    gap ~= 0 : the split says nothing about who names what
    gap <  0 : the AIs divide along some *other* line that cuts across
               this one, so this split is worse than no split at all
    """
    within, across = [], []
    for (a, b), d in dists.items():
        ca, cb = camp.get(a), camp.get(b)
        if ca is None or cb is None:
            continue
        (within if ca == cb else across).append(d)
    if not within or not across:
        return {"gap": None, "within": None, "across": None,
                "n_within": len(within), "n_across": len(across)}
    w, a = mean(within), mean(across)
    return {"gap": a - w, "within": w, "across": a,
            "n_within": len(within), "n_across": len(across)}


def best_split(surfaces: list[Surface],
               dists: dict[tuple[str, str], float]) -> dict:
    """The two-way split of the surfaces that best explains the gaps.

    Checks every way of cutting the surfaces in two (2^(n-1) - 1 of
    them, so 31 for six surfaces) and keeps the largest gap.  This is
    what makes the web-search claim falsifiable: a split only means
    something if it beats the alternatives, and if some other split
    beats it, that other split is itself the finding.
    """
    seen = set()
    for a, b in dists:
        seen.add(a)
        seen.add(b)
    ids = [s.model_id for s in surfaces if s.model_id in seen]
    n = len(ids)
    if n < 3:
        return {"gap": None, "camp_a": [], "camp_b": [], "n_splits": 0}
    best, best_mask = None, 0
    # ids[0] is pinned to side A, so each split is counted once.
    for mask in range(1, 1 << (n - 1)):
        camp = {ids[0]: True}
        for i in range(1, n):
            camp[ids[i]] = bool(mask & (1 << (i - 1)))
        r = split_gap(surfaces, dists, camp)
        if r["gap"] is not None and (best is None or r["gap"] > best["gap"]):
            best, best_mask = r, mask
    if best is None:
        return {"gap": None, "camp_a": [], "camp_b": [], "n_splits": 0}
    camp = {ids[0]: True}
    for i in range(1, n):
        camp[ids[i]] = bool(best_mask & (1 << (i - 1)))
    name = {s.model_id: s.name for s in surfaces}
    return {
        **best,
        "camp_a": [name.get(i, i) for i in ids if camp[i]],
        "camp_b": [name.get(i, i) for i in ids if not camp[i]],
        "n_splits": (1 << (n - 1)) - 1,
    }


def web_search_split(surfaces: list[Surface],
                     dists: dict[tuple[str, str], float]) -> dict:
    """Do surfaces that search the web agree with each other more?

    Reports the web-search split beside the best split found by
    `best_split`, because the web-search gap on its own cannot tell a
    real effect from an accident: a split that explains less than the
    best available one has not explained the disagreement, and the
    split that beats it is the thing worth showing instead.
    """
    flag = {s.model_id: s.web_search for s in surfaces}
    camp = {k: v for k, v in flag.items() if v is not None}
    web = split_gap(surfaces, dists, camp)
    best = best_split(surfaces, dists)

    name = {s.model_id: s.name for s in surfaces}
    # A hypothesis with no control group is not weak evidence -- it is no
    # evidence.  GenRank picks surfaces precisely because they all search
    # the web, so this is the expected case, not a data problem; say so and
    # fall back to whatever split does explain the gap.
    one_sided = len(set(camp.values())) < 2
    if one_sided or web["gap"] is None:
        verdict = "web search is not the line"
    elif best["gap"] is None or best["gap"] <= 1e-9:
        verdict = "no split explains anything"
    elif web["gap"] <= 0:
        verdict = "web search is not the line"
    elif web["gap"] >= best["gap"] - 1e-9:
        verdict = "web search is the strongest line"
    else:
        verdict = "web search explains part of it"
    return {
        "web_search": web,
        "best": best,
        "verdict": verdict,
        "web_camp": [name.get(k, k) for k, v in camp.items() if v],
        "no_web_camp": [name.get(k, k) for k, v in camp.items() if not v],
    }
