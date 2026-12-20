"""Rank candidates using correlation, spatial structure and classification.

Rankings compare candidates within one group of input sections. Alpha mixes
the expression estimates and pi sets the classifier weight.
"""
from __future__ import annotations
from types import MappingProxyType
import itertools
import math
import statistics

import numpy as np

VERSION = "four_geometries_independent_weights"
EPS = 1e-12
BASE = MappingProxyType(
    dict(active=2, raw_blend=0.0, bandwidth=0.35, feature_mode="svd")
)
GKEYS = (
    "boundary_base",
    "consensus_strength",
    "omega_context",
    "context_k",
    "geometry_dimension",
    "mls_k",
)
PARAMETERS = (
    *BASE,
    *GKEYS,
    "retrieval",
    "alpha",
    "final_class_blend",
    "id",
    "stage",
    "geometry_id",
)
CLASS = ("ACC", "ARI", "NMI", "MCC")
PCC = ("gene_PCC", "cell_PCC")
GEOMETRY = ("normalized_CD", "normalized_HD95", "normalized_HD", "normalized_Wz")


def key(c):
    return tuple(c[k] for k in (*GKEYS, "retrieval", "alpha", "final_class_blend"))


def config_only(c):
    return {k: c[k] for k in PARAMETERS if k in c}


def geometry_signature(c):
    return tuple(c[k] for k in GKEYS)


def diversity_signature(c):
    return (*geometry_signature(c), int(c["retrieval"]), float(c["alpha"]))


def _fmt(v):
    return format(float(v), ".6g")


def identify(c, stage):
    c = dict(c)
    c["stage"] = stage
    c["id"] = (
        f"{stage}_{c['geometry_id']}_r{int(c['retrieval'])}"
        f"_a{_fmt(c['alpha'])}_p{_fmt(c['final_class_blend'])}"
    )
    return c


def geometry_candidates():
    """Vary the boundary and consensus coefficients on a 2-by-2 grid."""
    fixed = dict(
        BASE,
        omega_context=0.7,
        context_k=20,
        geometry_dimension=50,
        mls_k=36,
        retrieval=32,
        alpha=1.0,
        final_class_blend=0.5,
    )
    # IDs are stable because they also determine the order of exact ties.
    grid = itertools.product((0.25, 0.5), (0.5, 0.75))
    return [
        identify(dict(fixed, boundary_base=b, consensus_strength=c, geometry_id=gid), "G")
        for gid, (b, c) in zip(("G01", "G02", "G04", "G05"), grid)
    ]


def _attribute(geometry, alpha, pi):
    return identify(
        dict(config_only(geometry), retrieval=32, alpha=alpha, final_class_blend=pi),
        "A",
    )


def paired_candidates(geometry):
    """Nine paired weights supply the expression and classification scores."""
    return [_attribute(geometry, i / 8, i / 8) for i in range(9)]


def attribute_candidates(geometries):
    """Cross five expression weights with all nine class weights."""
    return [
        _attribute(g, a / 8, p / 8)
        for g in geometries
        for a in range(0, 9, 2)
        for p in range(9)
    ]


def fine_candidates(coarse_rank, existing):
    """Refine alpha by one eighth around the leader and its distinct backup."""
    extra = {
        (base["geometry_id"], a)
        for base in coarse_rank["top2"]
        for a in (round(8 * base["alpha"]) - 1, round(8 * base["alpha"]) + 1)
    }
    geometries = {c["geometry_id"]: c for c in existing}
    return [
        _attribute(g, a / 8, p / 8)
        for gid, g in geometries.items()
        for a in range(1, 9, 2)
        if (gid, a) in extra
        for p in range(9)
    ]


def combine_scores(candidates, paired_scores):
    """Read expression scores at alpha and label scores at pi for each geometry."""
    result = []
    for candidate in candidates:
        alpha = candidate["alpha"]
        pi = candidate["final_class_blend"]
        expression = paired_scores[_attribute(candidate, alpha, alpha)["id"]]
        labels = paired_scores[_attribute(candidate, pi, pi)["id"]]
        value = {k: expression[k] for k in (*GEOMETRY, *PCC, "Moran_MAE", "Geary_MAE")}
        for k in ("Wz_constant_axis", "MSE"):
            if k in expression:
                value[k] = expression[k]
        value.update({k: labels[k] for k in CLASS})
        result.append(dict(value, candidate_id=candidate["id"]))
    return result


def aggregate_rows(rows, *, screen=False):
    """Average the two NN directions within each fold, then weight folds equally."""
    grouped = {}
    for row in rows:
        grouped.setdefault(row["candidate_id"], []).append(row)
    result = []
    expected_folds = None
    required = (
        (*GEOMETRY, *PCC, "Moran_MAE", "Geary_MAE", *CLASS)
        if any(("gene_PCC" in r for r in rows))
        else GEOMETRY
    )
    for cid, group in grouped.items():
        byfold = {}
        for x in group:
            byfold.setdefault(x["fold_id"], []).append(x)
        if expected_folds is None:
            expected_folds = set(byfold)
        if set(byfold) != expected_folds:
            raise ValueError(f"{cid}: incomplete fold cohort")
        folds = []
        for fid, rr in byfold.items():
            if len(rr) != 2 or {x["direction"] for x in rr} != {"GT_to_G", "G_to_GT"}:
                raise ValueError(f"{cid}, {fid}: exactly two directions required")
            if not all(k in x and math.isfinite(float(x[k])) for x in rr for k in required):
                raise ValueError(f"{cid}, {fid}: missing or nonfinite metric")
            if screen:
                # Average each direction pair first, then reduce in fold order.
                keys = (*required, "Wz_constant_axis", "MSE")
                folds.append([
                    (float(rr[0].get(k, 0)) + float(rr[1].get(k, 0))) * 0.5
                    for k in keys
                ])
                continue
            numeric = {
                k
                for x in rr
                for (k, v) in x.items()
                if isinstance(v, (int, float)) and (not isinstance(v, bool))
            }
            folds.append(
                {
                    k: statistics.mean((float(x[k]) for x in rr if k in x))
                    for k in numeric
                }
            )
        if screen:
            value = dict(zip(keys, np.mean(folds, axis=0).tolist()))
            for k in ("MSE", "Wz_constant_axis"):
                if not all(k in x for x in group):
                    value.pop(k)
        else:
            numeric = set().union(*(x.keys() for x in folds))
            value = {k: statistics.mean(x[k] for x in folds if k in x) for k in numeric}
        value.update(
            candidate_id=cid, n_folds=len(folds), n_directional_rows=len(group)
        )
        result.append(value)
    return result


def _ratio(value, reference):
    if reference <= EPS:
        return 1.0 if value <= EPS else value / EPS
    return value / reference


def _attach(rows, candidates):
    conf = {c["id"]: config_only(c) for c in candidates}
    assert len(conf) == len(candidates)
    return [dict(conf[r["candidate_id"]], **r) for r in rows]


def geometry_guard(row, reference):
    ratios = {k: _ratio(float(row[k]), float(reference[k])) for k in GEOMETRY}
    z_exempt = float(row.get("Wz_constant_axis", 0.0)) == 1.0
    passed = (
        ratios["normalized_CD"] <= 1.1 + EPS
        and ratios["normalized_HD95"] <= 1.1 + EPS
        and (ratios["normalized_HD"] <= 1.25 + EPS)
        and (z_exempt or ratios["normalized_Wz"] <= 1.25 + EPS)
    )
    return (bool(passed), ratios, z_exempt)


def rank_geometry(rows, candidates):
    """Rank geometries and filter candidates by normalized distances."""
    values = _attach(rows, candidates)
    for k in GEOMETRY:
        ordered = sorted((float(x[k]) for x in values))
        for r in values:
            v = float(r[k])
            lo = sum((x < v for x in ordered))
            ties = sum((x == v for x in ordered))
            r["rank_" + k] = (lo + (ties - 1) / 2) / max(len(ordered) - 1, 1)
    for r in values:
        use = GEOMETRY[:-1] if float(r.get("Wz_constant_axis", 0)) == 1.0 else GEOMETRY
        r["geometry_mean_rank"] = statistics.mean((r["rank_" + k] for k in use))
        r["native_default_tiebreak"] = (
            0 if geometry_signature(r) == (0.25, 0.5, 0.7, 20, 50, 36) else 1
        )
    values.sort(
        key=lambda r: (r["geometry_mean_rank"], r["native_default_tiebreak"], r["id"])
    )
    reference = dict(values[0])
    for r in values:
        (ok, ratios, exempt) = geometry_guard(r, reference)
        r.update(
            geometry_feasible=ok,
            geometry_ratios=ratios,
            Wz_constant_axis_exception=exempt,
        )
    selected = [config_only(x) for x in values if x["geometry_feasible"]][:2]
    assert selected
    return dict(
        status="passed",
        version=VERSION,
        reference=reference,
        ranked=values,
        selected=selected,
        requested_top_geometries=2,
        effective_top_geometries=len(selected),
    )


def _pcc_normalizers(values):
    maxima = {k: max((float(x[k]) for x in values)) for k in PCC}
    return (
        maxima,
        {k: "positive_relative" if maxima[k] > 0 else "absolute_0.01" for k in PCC},
    )


def _pcc_quality(row, maxima):
    scores = [
        float(row[k]) / maxima[k]
        if maxima[k] > 0
        else (float(row[k]) - maxima[k]) / 0.01
        for k in PCC
    ]
    return (statistics.mean(scores), max((1 - s for s in scores)))


def _pcc_loss(row, reference):
    pieces = {}
    for k in PCC:
        decline = max(float(reference[k]) - float(row[k]), 0.0)
        pieces[k] = (
            decline / float(reference[k])
            if float(reference[k]) > 0
            else 0.05 * decline / 0.01
        )
    return (max(pieces.values()), pieces)


def rank_attribute(rows, candidates, geometry_reference, phase):
    """Compare correlation and spatial structure subject to classification bounds."""
    values = _attach(rows, candidates)
    for r in values:
        assert all(
            (
                math.isfinite(float(r[k]))
                for k in (*PCC, "Moran_MAE", "Geary_MAE", *CLASS, *GEOMETRY)
            )
        ), r["id"]
        (ok, ratios, exempt) = geometry_guard(r, geometry_reference)
        r.update(
            geometry_feasible=ok,
            geometry_ratios=ratios,
            Wz_constant_axis_exception=exempt,
        )
    pool = [r for r in values if r["geometry_feasible"]]
    assert pool, "No candidate passed the geometry thresholds."
    (maxima, fallbacks) = _pcc_normalizers(pool)
    cbest = {k: max((float(r[k]) for r in pool)) for k in CLASS}
    cscale = {k: max(abs(cbest[k]), 0.02) for k in CLASS}
    for r in values:
        deficits = [max(0.0, cbest[k] - float(r[k])) / cscale[k] for k in CLASS]
        r["class_max_deficit"] = max(deficits)
        r["class_mean_deficit"] = statistics.mean(deficits)
        r["class_balanced_score"] = 1 - r["class_mean_deficit"]
        (r["PCC_balanced_score"], r["PCC_max_deficit"]) = _pcc_quality(r, maxima)
    cp = min(
        pool,
        key=lambda r: (
            -r["PCC_balanced_score"],
            r["PCC_max_deficit"],
            r["class_max_deficit"],
            r["class_mean_deficit"],
            r["id"],
        ),
    )
    thresholds = {k: float(cp[k]) - max(0.02, 0.1 * abs(float(cp[k]))) for k in CLASS}
    for r in values:
        (loss, pieces) = _pcc_loss(r, cp)
        ir = _ratio(float(r["Moran_MAE"]), float(cp["Moran_MAE"]))
        cr = _ratio(float(r["Geary_MAE"]), float(cp["Geary_MAE"]))
        score = max(ir, cr)
        gain = 1 - score
        cls = all((float(r[k]) >= thresholds[k] - EPS for k in CLASS))
        required = 2 * loss
        structure_ok = loss <= 0.1 + EPS and gain >= required - EPS
        is_cp = r["id"] == cp["id"]
        r.update(
            PCC_loss=loss,
            PCC_loss_components=pieces,
            I_ratio=ir,
            C_ratio=cr,
            S=score,
            mean_structure_ratio=(ir + cr) / 2,
            structural_gain=gain,
            required_structural_gain=required,
            class_guard_passed=cls,
            class_thresholds=thresholds,
            structure_tradeoff_feasible=bool(structure_ok),
            is_cP=is_cp,
            feasible=bool(r["geometry_feasible"] and cls and (structure_ok or is_cp)),
        )
    sortkey = lambda r: (
        r["S"],
        r["mean_structure_ratio"],
        r["PCC_loss"],
        r["class_max_deficit"],
        r["class_mean_deficit"],
        r["id"],
    )
    ranked = sorted([r for r in values if r["feasible"]], key=sortkey)
    assert any((r["is_cP"] for r in ranked))
    for i, r in enumerate(ranked, 1):
        r["selection_rank"] = i
    selected = choose_two(ranked, values)
    return dict(
        status="passed",
        version=VERSION,
        phase=phase,
        cP=config_only(cp),
        cP_metrics={
            k: float(cp[k]) for k in (*PCC, "Moran_MAE", "Geary_MAE", *CLASS, *GEOMETRY)
        },
        PCC_normalizers=maxima,
        PCC_nonpositive_fallbacks=fallbacks,
        zero_structure_baseline_epsilon=EPS,
        geometry_reference=geometry_reference,
        class_thresholds=thresholds,
        ranked=ranked,
        all_scored=values,
        top2=[config_only(x) for x in selected],
        structure_goal_met=bool(
            ranked[0]["structural_gain"] > EPS and (not ranked[0]["is_cP"])
        ),
        explicit_fallback_to_cP=bool(ranked[0]["is_cP"]),
    )


def choose_two(ranked, all_scored):
    """Select a distinct backup for refinement, flagging any relaxed selection."""
    assert ranked
    first = ranked[0]
    signature = diversity_signature(first)
    preferred = [r for r in ranked[1:] if diversity_signature(r) != signature]
    if preferred:
        second = preferred[0]
    else:
        backup = [
            r
            for r in all_scored
            if r["id"] != first["id"]
            and diversity_signature(r) != signature
            and r.get("geometry_feasible", False)
            and r.get("class_guard_passed", True)
        ]
        if not backup:
            backup = [
                r
                for r in all_scored
                if r["id"] != first["id"] and diversity_signature(r) != signature
            ]
        assert backup, "No distinct geometry, retrieval count or alpha is available."
        second = min(
            backup,
            key=lambda r: (
                r.get("S", float("inf")),
                r.get("mean_structure_ratio", float("inf")),
                r.get("PCC_loss", float("inf")),
                r.get("class_max_deficit", float("inf")),
                r.get("class_mean_deficit", float("inf")),
                r["id"],
            ),
        )
        second["backup_not_joint_feasible"] = not second.get("feasible", False)
    return [first, second]


def confirmation_candidates(rank):
    """Recheck the screen winner and the PCC reference only if they differ."""
    winner, reference = rank["top2"][0], rank["cP"]
    return [] if winner["id"] == reference["id"] else [winner, reference]
