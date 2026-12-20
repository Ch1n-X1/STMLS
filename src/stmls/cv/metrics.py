"""Metrics for cross-validation on observed sections.

The spatial graph uses six directed neighbors per point by default.
Cell-wise Pearson correlations accumulate float64 sums in blocks of 32 genes.
"""
from __future__ import annotations

import hashlib

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import wasserstein_distance
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    matthews_corrcoef,
)

EPS = 1e-12


def _geometry(gt, pred):
    (f, fi) = cKDTree(pred).query(gt, workers=1)
    (r, ri) = cKDTree(gt).query(pred, workers=1)
    return (
        dict(
            CD=float((f.mean() + r.mean()) / 2),
            HD=float(max(f.max(), r.max())),
            HD95=float(max(np.quantile(f, 0.95), np.quantile(r, 0.95))),
        ),
        (f, fi, r, ri),
    )


def _neighbors(coords, k=6):
    n = len(coords)
    if n < 2:
        raise ValueError("A spatial graph requires at least two points.")
    kk = min(k, n - 1)
    (_, idx) = cKDTree(coords).query(coords, k=min(n, kk + 2), workers=1)
    legal = idx != np.arange(n)[:, None]
    order = np.where(legal, np.arange(idx.shape[1])[None, :], idx.shape[1])
    pos = np.argsort(order, axis=1, kind="stable")[:, :kk]
    j = np.take_along_axis(idx, pos, axis=1)
    return sparse.csr_matrix(
        (np.full(n * kk, 1.0 / kk), (np.repeat(np.arange(n), kk), j.ravel())),
        shape=(n, n),
    )


def _autocorr(values, w):
    v = np.asarray(values, np.float64)
    n = len(v)
    z = v - v.mean(axis=0)
    den = np.square(z).sum(axis=0)
    cross = (z * (w @ z)).sum(axis=0)
    incoming = np.asarray(w.sum(axis=0)).ravel()
    im = np.divide(cross, den, out=np.full(v.shape[1], np.nan), where=den > EPS)
    sq = (np.square(z) * (1 + incoming[:, None])).sum(axis=0) - 2 * cross
    ge = np.divide(
        (n - 1) * sq / (2 * n), den, out=np.full(v.shape[1], np.nan), where=den > EPS
    )
    return (im, ge)


def _truth(validation):
    if isinstance(validation, dict):
        x = validation.get("expression", validation.get("X"))
        meta = validation
    elif isinstance(validation, (tuple, list)) and len(validation) == 2:
        (x, meta) = validation
    elif isinstance(validation, (tuple, list)) and len(validation) >= 3:
        (x, coords, labels) = validation[:3]
        meta = dict(coords=coords, labels=labels)
        if len(validation) > 3:
            meta["genes"] = validation[3]
    else:
        raise ValueError(
            "Provide validation as a mapping, (X, metadata) or (X, coords, labels)."
        )
    coords = np.asarray(meta.get("coords", meta.get("xyz")), np.float64)
    labels = np.asarray(meta.get("labels", meta.get("label"))).astype(str)
    if x is None or x.shape[0] != len(coords) or len(labels) != len(coords):
        raise ValueError("Invalid validation shapes.")
    return (x, coords, labels, meta)


def _prediction(prediction, require_expression=True):
    c = np.asarray(prediction.get("coords_pred", prediction.get("coords")), np.float64)
    x = prediction.get("expression_pred", prediction.get("expression"))
    if "labels" in prediction:
        y = np.asarray(prediction["labels"]).astype(str)
    else:
        names = np.asarray(prediction["label_names"]).astype(str)
        hard = prediction.get("hard_label_id")
        if hard is None:
            hard = np.asarray(prediction["probability"]).argmax(axis=1)
        y = names[np.asarray(hard, int)]
    if (
        require_expression
        and x is None
        or (x is not None and x.shape[0] != len(c))
        or len(y) != len(c)
    ):
        raise ValueError("Invalid prediction shapes.")
    return (x, c, y)


def prepare_context(
    prediction_dict,
    validation_tuple,
    *,
    matching_dims=3,
    graph_dims=None,
    attribute_mask=None,
):
    """Cache nearest-neighbor matches and graphs across alpha and pi values."""
    (_, gt, _, meta) = _truth(validation_tuple)
    (_, pred, _) = _prediction(prediction_dict, require_expression=False)
    if gt.ndim != 2 or pred.ndim != 2 or gt.shape[1] != 3 or (pred.shape[1] != 3):
        raise ValueError("Expected an (n, 3) array of XYZ coordinates for each section.")
    if not np.isfinite(gt).all() or not np.isfinite(pred).all():
        raise ValueError("Nonfinite coordinates.")
    if matching_dims not in (2, 3):
        raise ValueError("matching_dims must be 2 or 3.")
    graph_dims = matching_dims if graph_dims is None else graph_dims
    (geom, raw) = _geometry(gt, pred)
    lo = gt.min(0)
    scale = np.ptp(gt, axis=0)
    constant = scale <= EPS
    scale[constant] = 1.0
    (norm, _) = _geometry((gt - lo) / scale, (pred - lo) / scale)
    wz = float(wasserstein_distance(gt[:, 2], pred[:, 2]))
    norm_wz = wz / scale[2]
    if matching_dims == 3:
        (_, fi, _, ri) = raw
    else:
        (_, fi) = cKDTree(pred[:, :matching_dims]).query(
            gt[:, :matching_dims], workers=1
        )
        (_, ri) = cKDTree(gt[:, :matching_dims]).query(
            pred[:, :matching_dims], workers=1
        )
    if attribute_mask is None:
        attribute_mask = meta.get("attribute_mask")
    mask = (
        np.ones(len(gt), bool)
        if attribute_mask is None
        else np.asarray(attribute_mask, bool)
    )
    if mask.shape != (len(gt),):
        raise ValueError("attribute_mask must contain one value per validation point.")
    frows = np.flatnonzero(mask)
    rrows = np.flatnonzero(mask[ri])
    scopes = {}
    for direction, grows, prows, query in [
        ("GT_to_G", frows, fi[frows], gt[frows, :graph_dims]),
        ("G_to_GT", ri[rrows], rrows, pred[rrows, :graph_dims]),
    ]:
        scopes[direction] = dict(
            gt_rows=grows, pred_rows=prows, graph=_neighbors(query, 6)
        )
    return dict(
        N_GT=len(gt),
        N_pred=len(pred),
        matching_dims=matching_dims,
        graph_dims=graph_dims,
        GT_XYZ_sha256=hashlib.sha256(np.ascontiguousarray(gt).tobytes()).hexdigest(),
        pred_XYZ_sha256=hashlib.sha256(
            np.ascontiguousarray(pred).tobytes()
        ).hexdigest(),
        attribute_mask_sha256=hashlib.sha256(
            np.ascontiguousarray(mask).tobytes()
        ).hexdigest(),
        geometry={
            **geom,
            **{"normalized_" + k: v for (k, v) in norm.items()},
            "Wz": wz,
            "normalized_Wz": norm_wz,
            "Wz_constant_axis": float(constant[2]),
        },
        normalization=dict(
            GT_min=lo.tolist(),
            GT_range_replaced_for_constant_axes=scale.tolist(),
            constant_GT_axes=np.flatnonzero(constant).tolist(),
            prediction_clipped=False,
        ),
        scopes=scopes,
    )


def _dense(x, rows, columns):
    if sparse.issparse(x):
        return x[:, columns][rows].toarray().astype(np.float64)
    return np.asarray(x[:, columns][rows], np.float64)


def _expression(x, pred, scope):
    rows = scope["gt_rows"]
    pp = scope["pred_rows"]
    w = scope["graph"]
    n = len(rows)
    g = x.shape[1]
    if g != pred.shape[1]:
        raise ValueError("Prediction gene count/order must match validation.")
    stats = np.zeros((n, 5), np.float64)
    pcc = []
    mit = []
    mip = []
    get = []
    gep = []
    ct = cp = zt = zp = 0
    error = np.zeros(2)
    gtzero = np.ones(n, bool)
    przero = np.ones(n, bool)
    for a in range(0, g, 32):
        b = min(a + 32, g)
        u = _dense(x, rows, slice(a, b))
        v = _dense(pred, pp, slice(a, b))
        if not np.isfinite(u).all() or not np.isfinite(v).all():
            raise ValueError("Nonfinite expression.")
        u0 = u - u.mean(0)
        v0 = v - v.mean(0)
        sx = np.square(u0).sum(0)
        sy = np.square(v0).sum(0)
        den = np.sqrt(sx * sy)
        pcc.append(
            np.divide((u0 * v0).sum(0), den, out=np.zeros(b - a), where=den > EPS)
        )
        stats[:, 0] += u.sum(1)
        stats[:, 1] += v.sum(1)
        stats[:, 2] += (u * u).sum(1)
        stats[:, 3] += (v * v).sum(1)
        stats[:, 4] += (u * v).sum(1)
        (i, c) = _autocorr(u, w)
        (j, d) = _autocorr(v, w)
        mit.append(i)
        mip.append(j)
        get.append(c)
        gep.append(d)
        ct += int((np.var(u, axis=0) <= EPS).sum())
        cp += int((np.var(v, axis=0) <= EPS).sum())
        zt += int(np.count_nonzero(u == 0))
        zp += int(np.count_nonzero(v == 0))
        gtzero &= np.all(u == 0, axis=1)
        przero &= np.all(v == 0, axis=1)
        diff = u - v
        error += np.array([(diff * diff).sum(), np.abs(diff).sum()])
    den = np.sqrt(
        np.maximum(stats[:, 2] - stats[:, 0] ** 2 / g, 0)
        * np.maximum(stats[:, 3] - stats[:, 1] ** 2 / g, 0)
    )
    cells = np.divide(
        stats[:, 4] - stats[:, 0] * stats[:, 1] / g,
        den,
        out=np.zeros(n),
        where=den > EPS,
    )
    out = dict(
        gene_PCC=float(np.concatenate(pcc).mean()),
        cell_PCC=float(cells.mean()),
        gene_count=g,
        expression_n=n,
        constant_truth_genes=ct,
        constant_pred_genes=cp,
        constant_cell_pairs=int((den <= EPS).sum()),
        allzero_truth_cell_pairs=int(gtzero.sum()),
        allzero_pred_cell_pairs=int(przero.sum()),
        truth_zero_fraction=zt / (n * g),
        prediction_zero_fraction=zp / (n * g),
        MSE=error[0] / (n * g),
        MAE=error[1] / (n * g),
    )
    for name, t, p in [
        ("Moran", np.concatenate(mit), np.concatenate(mip)),
        ("Geary", np.concatenate(get), np.concatenate(gep)),
    ]:
        valid = np.isfinite(t)
        joint = valid & np.isfinite(p)
        loss = np.abs(t - p)
        out[name + "_MAE"] = (
            float(np.where(np.isfinite(loss[valid]), loss[valid], 1.0).mean())
            if valid.any()
            else float("nan")
        )
        out[name + "_valid_fraction"] = float(joint.sum() / max(valid.sum(), 1))
    return out


def _classify(truth, pred):
    labels = np.unique(truth)
    return dict(
        ACC=float(accuracy_score(truth, pred)),
        ARI=float(adjusted_rand_score(truth, pred)),
        NMI=float(normalized_mutual_info_score(truth, pred)),
        MCC=float(matthews_corrcoef(truth, pred)),
        macro_F1=float(
            f1_score(truth, pred, labels=labels, average="macro", zero_division=0)
        ),
        classification_n=len(truth),
        truth_class_count=len(labels),
        unpredicted_truth_class_count=len(set(truth) - set(pred)),
    )


def evaluate_prediction(
    prediction_dict,
    validation_tuple,
    *,
    matching_dims=3,
    graph_dims=None,
    attribute_mask=None,
    gene_names=None,
    context=None,
):
    """Return validation metrics for both nearest-neighbor directions.

    Match the two point sets in XY or XYZ before applying the attribute mask.
    Geometry scores use all XYZ coordinates supplied for this fold.
    """
    (x, gt, labels, meta) = _truth(validation_tuple)
    (px, pred, py) = _prediction(prediction_dict)
    names = (
        gene_names
        if gene_names is not None
        else meta.get("genes", meta.get("gene_names"))
    )
    if names is not None and prediction_dict.get("gene_names") is not None:
        np.testing.assert_array_equal(
            np.asarray(names).astype(str),
            np.asarray(prediction_dict["gene_names"]).astype(str),
        )
    if context is None:
        context = prepare_context(
            prediction_dict,
            validation_tuple,
            matching_dims=matching_dims,
            graph_dims=graph_dims,
            attribute_mask=attribute_mask,
        )
    if context["N_GT"] != len(gt) or context["N_pred"] != len(pred):
        raise ValueError("Context belongs to other point clouds.")
    if (
        context["GT_XYZ_sha256"]
        != hashlib.sha256(np.ascontiguousarray(gt).tobytes()).hexdigest()
        or context["pred_XYZ_sha256"]
        != hashlib.sha256(np.ascontiguousarray(pred).tobytes()).hexdigest()
    ):
        raise ValueError("Coordinates changed. Rebuild the matching context.")
    current_mask = (
        attribute_mask if attribute_mask is not None else meta.get("attribute_mask")
    )
    current_mask = (
        np.ones(len(gt), bool)
        if current_mask is None
        else np.asarray(current_mask, bool)
    )
    if (
        context["attribute_mask_sha256"]
        != hashlib.sha256(np.ascontiguousarray(current_mask).tobytes()).hexdigest()
    ):
        raise ValueError("Attribute mask changed. Rebuild the matching context.")
    result = []
    for direction, scope in context["scopes"].items():
        row = dict(
            direction=direction,
            N_GT=len(gt),
            N_pred=len(pred),
            matching_dims=context["matching_dims"],
            graph_dims=context["graph_dims"],
            graph_k=6,
            **context["geometry"],
            **_expression(x, px, scope),
            **_classify(labels[scope["gt_rows"]], py[scope["pred_rows"]]),
        )
        result.append(row)
    return result


def evaluate_geometry(prediction_dict, validation_tuple, **kwargs):
    """Compute raw and normalized distances from predicted XYZ coordinates."""
    (_, gt, _, _) = _truth(validation_tuple)
    pred = np.asarray(
        prediction_dict.get("coords_pred", prediction_dict.get("coords")), np.float64
    )
    (geom, _) = _geometry(gt, pred)
    lo = gt.min(0)
    scale = np.ptp(gt, axis=0)
    constant = scale <= EPS
    scale[constant] = 1.0
    (norm, _) = _geometry((gt - lo) / scale, (pred - lo) / scale)
    wz = float(wasserstein_distance(gt[:, 2], pred[:, 2]))
    return dict(
        direction="symmetric",
        N_GT=len(gt),
        N_pred=len(pred),
        **geom,
        **{"normalized_" + k: v for (k, v) in norm.items()},
        Wz=wz,
        normalized_Wz=wz / scale[2],
        Wz_constant_axis=float(constant[2]),
    )
