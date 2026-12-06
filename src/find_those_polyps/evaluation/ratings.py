"""Ratings of how well every task separates encoders and of how informative every metric is.

Both ratings rest on paired differences. The per image records of every model are aligned on their
test images, and every model receives the same resamples of those images, so the difference between
two models is resampled as one statistic and its noise excludes the variation that both share.
Metrics are averaged over the seeds of a protocol on every resample.

Encoders pretrained on some data form the pool, and those pretrained on nothing, such as the
handcrafted colour and texture statistics or an untrained network, are references. Variants of one
encoder at several input sizes count once, through the best of them. Every setting, a task under a
protocol on the full label budget, gets independent flags.

Resolvability compares every pair of pooled encoders with Holm's correction. Metrics that are a mean
over images, such as the Dice score or the retrieval metrics, are compared by the exact paired sign
flip permutation test of the mean difference, which stays valid on small test sets where bootstrap
error bars are too narrow (Bowyer et al. 2025). It enumerates every sign pattern up to `EXACT_FLIPS`
images and draws `FLIPS` patterns beyond. Other metrics, computed on the whole test set, are
compared by the paired bootstrap. A setting is resolved when a pair differs at level `ALPHA`,
equivalent when every 90% paired interval lies inside the region of practical equivalence,
underpowered when neither holds and the minimum detectable effect, 2.80 times the median standard
error of the differences, exceeds that region, and inconclusive otherwise. Saturation is the index
of Akhtar et al. (2026), `exp(-R**2)` with R the gap between the first and the k-th pooled encoder
over the paired standard error of that gap, for k up to five. A setting is ceiling bound when the
interval of the best encoder reaches the ideal value of the metric. The floor test is the one sided
paired interval of the best pooled encoder minus the best reference, and a setting is floor level
when its lower bound is at most zero, or for a mean over images when the one sided sign flip test
does not find the best pooled encoder above the best reference. A setting is pool sensitive when
dropping one encoder changes a flag that stays defined. A setting is small when it has fewer than
`SMALL` test images, since bootstrap rankings are untrustworthy around ten cases (Wiesenfarth et al.
2021), and small settings stay out of the core subset however their tests come out.

The region of practical equivalence of a metric is `ROPE_FRACTION` of its range, the 0.01 of
accuracy that Benavoli et al. (2017) use, scaled so that it has the same relative size for every
metric. Metrics are rated over all settings of a family of tasks, since one setting holds few
encoders. Discriminative power is the share of pooled pairs that differ after Holm's correction
(Sakai 2007), the swap rate the share of resamples reversing the sign of a pair, and the seed
reliability the intraclass correlation ICC(1,k) of encoders over seeds. Two metrics agree by the
Kendall tau of the pairwise verdicts they give over all settings, and metrics agreeing at 0.8 or
more are clustered together.
"""

import argparse
import gzip
import math
import pickle
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from numpy.typing import NDArray
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import skew

from find_those_polyps.evaluation.records import DETECTION_COLUMNS, matches_from_records
from find_those_polyps.logging import get_logger
from find_those_polyps.metrics import MASKED, METRIC_INFO, metric_names, score
from find_those_polyps.metrics.bootstrap import (
    RESAMPLES,
    SLOW_RESAMPLES,
    Statistic,
    clustering_statistic,
    draws,
    index_rows,
    matched_statistic,
    mean_statistic,
    prediction_statistic,
)
from find_those_polyps.metrics.detection import DETECTION, IOU_THRESHOLDS
from find_those_polyps.metrics.retrieval import CLUSTERING, RETRIEVAL
from find_those_polyps.tasks.schema import Target, TaskKind, TaskSpec

log = get_logger(__name__)

UNTRAINED = "none"
"""Pretraining recorded on the leaderboard for references, the models that saw no data."""
MAIN = ("linear", "linear_seg", "linear_det")
"""Protocols that serve as the main protocol of a task, the first present being used."""
ALPHA = 0.05
"""Family wise error rate of the pairwise tests of a setting, and level of the one sided tests."""
POWER_FACTOR = 2.80
"""Minimum detectable effect in standard errors, for a power of 0.8 at a two sided 0.05."""
ROPE_FRACTION = 0.01
"""Half width of the region of practical equivalence, as a fraction of the range of a metric."""
SATURATED = 0.7
"""Saturation index from which a setting is saturated, the high regime of Akhtar et al."""
TOP_K = 5
"""Number of leading encoders compared by the saturation index."""
AGREEING = 0.8
"""Kendall tau from which two metrics fall in the same cluster."""
MIN_ENCODERS = 5
"""Pretrained encoders that some setting of a family needs before the Kendall tau between metrics,
the clusters built on it and the choices that depend on them are reported. With fewer, tau only
takes a few coarse values, so that a single discordant pair decides it."""
METRIC_RESAMPLES = 200
"""Resamples of the metrics other than the primary one."""
EXACT_FLIPS = 16
"""Largest number of images whose sign patterns the sign flip test enumerates in full."""
FLIPS = 10000
"""Sign patterns drawn by the sign flip test on more images."""
SMALL = 20
"""Test images below which a setting is small. It is a choice of this benchmark, between the ten
cases at which Wiesenfarth et al. (2021) find bootstrap rankings untrustworthy and the median of
twenty cases of biomedical challenges, since the literature sets no minimum."""
AGREEMENT = 1e-6
"""Largest difference between the score recomputed from records and the leaderboard score."""
SIGNED = frozenset({"mcc", "cohen_kappa", "quadratic_kappa", "linear_kappa", "spearman"})
"""Metrics ranging over [-1, 1]."""

VALIDITY = {
    "mcc": "Metrics Reloaded option, prevalence dependent, document the 0/0 convention",
    "auroc": "Default multi threshold metric, add a proper scoring rule near the ceiling",
    "quadratic_kappa": "Community standard, report linear kappa and never average across scales",
    "dice": "Default with NSD, computed per image, IoU is redundant",
    "box_ap50": "Standardised AP, state the matching rule and the interpolation",
    "map_at_r": "Outside Metrics Reloaded, keeps resolution where precision at 1 saturates",
    "ami": "Chance corrected, ARI suits balanced references",
}
"""Fit of common primary metrics with Metrics Reloaded and the literature, from the report."""

TASK_COLUMNS = [
    "task",
    "protocol",
    "family",
    "primary_metric",
    "n",
    "small",
    "pool",
    "references",
    "rope",
    "best_model",
    "best",
    "pairs",
    "resolved_pairs",
    "resolved_pairs_bh",
    "p_checked",
    "p_agreement",
    "skewness",
    "mde",
    "status",
    "saturation",
    "saturated",
    "ceiling_bound",
    "floor_model",
    "floor_gap",
    "floor_lower",
    "floor_level",
    "floor_normalised",
    "above_floor",
    "p_rank1",
    "snr",
    "snr_rank",
    "pool_sensitive",
    "sensitive_to",
    "hard_share",
    "main",
    "core",
    "registry_version",
]
"""Columns of the task ratings."""

METRIC_COLUMNS = [
    "family",
    "metric",
    "primary",
    "settings",
    "pairs",
    "discriminative_power",
    "swap_rate",
    "seed_reliability",
    "tau_primary",
    "cluster",
    "dominated_by",
    "secondary",
    "validity",
]
"""Columns of the metric ratings."""

Records = dict[int, pd.DataFrame]
"""Per image records of one model on one setting, keyed by seed and sorted by image."""


@dataclass
class Measured:
    """One metric of every model on one setting.

    Attributes:
        points: Value on all images, averaged over seeds, of shape `(M,)`.
        draws: Value on every shared resample, averaged over seeds, of shape `(M, B)`.
        seeds: Value on all images of every seed, of shape `(M, S)`, NaN beyond the seeds of a
            model.
        images: Value on every image, averaged over seeds, of shape `(M, N)`, for metrics that
            are a mean over images and None for the others.
    """

    points: NDArray[np.float64]
    draws: NDArray[np.float64]
    seeds: NDArray[np.float64]
    images: NDArray[np.float64] | None = None


@dataclass
class Setting:
    """Measurements of the models of one task under one protocol on the full label budget.

    Attributes:
        task: Task identifier.
        protocol: Protocol name.
        kind: Kind of the task.
        n_classes: Number of classes of the task.
        primary: Primary metric of the setting.
        n: Number of test images shared by every model.
        models: Model names.
        pretrained: Whether each model is pretrained on some data, of shape `(M,)`.
        metrics: Measurement of every metric, the primary one first.
        hard_share: Share of images that every model gets wrong with every seed, NaN when the
            records do not say whether an image is right.
        version: Registry versions of the leaderboard rows.
        wrong: Whether every seed of each model gets each image wrong, of shape `(M, N)`, None
            when the records do not say whether an image is right.
        sample_ids: Identifiers of the shared images, in the order of the measurements.
    """

    task: str
    protocol: str
    kind: TaskKind
    n_classes: int
    primary: str
    n: int
    models: list[str]
    pretrained: NDArray[np.bool_]
    metrics: dict[str, Measured] = field(default_factory=dict)
    hard_share: float = float("nan")
    version: str = ""
    wrong: NDArray[np.bool_] | None = None
    sample_ids: tuple[str, ...] = ()

    @property
    def family(self) -> str:
        """Group of settings whose metrics are rated together."""
        return family(self.kind, self.protocol, self.n_classes)


def family(kind: TaskKind, protocol: str, n_classes: int) -> str:
    """Group of settings sharing their metrics, by protocol output and task kind.

    Args:
        kind: Kind of the task.
        protocol: Protocol name.
        n_classes: Number of classes of the task.

    Returns:
        `retrieval` or `clustering` for those protocols, the task kind otherwise, with `binary`
        appended for binary single label tasks.
    """
    if protocol == "retrieval":
        return "retrieval"
    if protocol == "kmeans":
        return "clustering"
    binary = kind in (TaskKind.CLASSIFICATION, TaskKind.ORDINAL) and n_classes == 2
    return f"{kind.value} binary" if binary else kind.value


def metric_range(metric: str, kind: TaskKind, n_classes: int) -> float:
    """Width of the range of values of a metric, from ideal to worst or to chance.

    Args:
        metric: Name of the metric.
        kind: Kind of the task, which tells the grade error of ordinal tasks from the pixel error
            of segmentation.
        n_classes: Number of classes of the task.

    Returns:
        2 for metrics over [-1, 1] and the multiclass Brier score, the number of classes minus one
        for the grade error and the coverage error, the log loss of the uniform prediction for the
        log loss, and 1 otherwise.
    """
    if metric in SIGNED or metric == "brier":
        return 2.0
    if metric == "coverage_error" or (metric == "mae" and kind not in MASKED):
        return float(n_classes - 1)
    if metric == "log_loss":
        return math.log(n_classes)
    return 1.0


def ideal(metric: str) -> float:
    """Best attainable value of a metric, 1 for scores and 0 for losses, NaN when it varies."""
    if metric == "coverage_error":
        return float("nan")
    return 1.0 if _higher(metric) else 0.0


def _higher(metric: str) -> bool:
    """Whether larger values of a metric are better, True for unknown metrics."""
    return METRIC_INFO[metric].higher_is_better if metric in METRIC_INFO else True


def candidates(spec: TaskSpec, protocol: str, columns: Iterable[str]) -> list[str]:
    """Metrics recomputable from the records of a protocol, as reported by it.

    Args:
        spec: Task of the records.
        protocol: Protocol of the records.
        columns: Columns of the records.

    Returns:
        The metric names, in reporting order.
    """
    present = set(columns)
    if protocol == "retrieval":
        return [m for m in RETRIEVAL if m in present]
    if protocol == "kmeans":
        return list(CLUSTERING)
    if spec.kind in MASKED:
        return [m for m in metric_names(spec.kind, len(spec.classes)) if m in present]
    if spec.kind is TaskKind.DETECTION:
        return list(DETECTION)
    return list(metric_names(spec.kind, len(spec.classes)))


Group = tuple[list[str], Callable[[NDArray[np.intp]], dict[str, float]]]
"""Metrics computed together on a resample, with the function returning all of them."""


def statistics(
    spec: TaskSpec, protocol: str, frame: pd.DataFrame, metrics: Sequence[str]
) -> tuple[dict[str, Statistic], Group]:
    """Resampled statistics of every metric from the records of one seed.

    Means of per image columns and metrics with a fast resampled version get their own statistic.
    The others recompute a metric suite and are grouped, so that one call per resample serves all
    of them.

    Args:
        spec: Task of the records.
        protocol: Protocol of the records.
        frame: Records of one model and seed, sorted by image.
        metrics: Metrics to compute, from `candidates`.

    Returns:
        The statistics of single metrics, and the grouped metrics with their function.
    """
    n_classes = len(spec.classes)
    if protocol == "kmeans":
        labels = np.array([spec.classes.index(t) for t in frame["target"]], dtype=np.int64)
        clusters = frame["cluster"].to_numpy(dtype=np.int64)
        return {m: clustering_statistic(m, labels, clusters) for m in metrics}, ([], dict)
    if protocol == "retrieval" or spec.kind in MASKED:
        return {m: mean_statistic(frame[m].to_numpy(dtype=float)) for m in metrics}, ([], dict)
    if spec.kind is TaskKind.DETECTION:
        matched = matches_from_records(frame, len(IOU_THRESHOLDS))
        return {m: matched_statistic(m, matched, n_classes) for m in metrics}, ([], dict)
    probabilities = frame[[f"p_{c}" for c in spec.classes]].to_numpy(dtype=np.float64)
    targets = _targets(spec, frame["target"])
    singles: dict[str, Statistic] = {}
    grouped = []
    for metric in metrics:
        statistic = prediction_statistic(spec.kind, metric, probabilities, targets, n_classes)
        if getattr(statistic, "slow", False):
            grouped.append(metric)
        else:
            singles[metric] = statistic

    def suite(index: NDArray[np.intp]) -> dict[str, float]:
        chosen = tuple(targets[i] for i in index)
        return score(spec.kind, probabilities[index], chosen, n_classes, grouped)

    return singles, (grouped, suite)


def _targets(spec: TaskSpec, column: pd.Series) -> tuple[Target, ...]:
    """Class indices, or indicator vectors for multilabel tasks, of the recorded targets."""
    if spec.kind is TaskKind.MULTILABEL:
        return tuple(
            np.array([c in str(v).split("|") for c in spec.classes], dtype=np.int64)
            if isinstance(v, str)
            else np.zeros(len(spec.classes), dtype=np.int64)
            for v in column
        )
    return tuple(spec.classes.index(str(v)) for v in column)


@dataclass
class Part:
    """Measurements of one model on one setting, which `combine` gathers over the models.

    Attributes:
        points: Value of every metric on all images, one per seed.
        sampled: Values of every metric on the shared resamples, one array per seed.
        images: Value of every metric on every image, averaged over seeds, for metrics that are
            a mean over images.
        wrong: Whether every seed gets each image wrong, None when the records do not tell.
    """

    points: dict[str, list[float]]
    sampled: dict[str, list[NDArray[np.float64]]]
    images: dict[str, NDArray[np.float64]]
    wrong: NDArray[np.bool_] | None


def _metrics(spec: TaskSpec, protocol: str, primary: str, records: Records) -> list[str]:
    """Metrics measured on a setting, the primary one first."""
    columns = next(iter(records.values())).columns
    return [primary] + [m for m in candidates(spec, protocol, columns) if m != primary]


def measure_model(
    spec: TaskSpec,
    protocol: str,
    primary: str,
    model: Records,
    *,
    resamples: int = RESAMPLES,
    metric_resamples: int = METRIC_RESAMPLES,
) -> Part:
    """Every metric of one model on the shared resamples of the test images.

    The resamples depend on the number of images only, so the parts of the models of a setting
    measured apart, in any order or process, pair as if they were measured together. The records
    were checked when they were read, so scikit-learn skips validating its inputs on every
    resample, which changes no value.

    Args:
        spec: Task of the records.
        protocol: Protocol of the records.
        primary: Primary metric, which receives `resamples` resamples.
        model: Records of the model, aligned on the images of the setting.
        resamples: Resamples of the primary metric.
        metric_resamples: Resamples of the other metrics.

    Returns:
        The measurements of the model.
    """
    metrics = _metrics(spec, protocol, primary, model)
    count = {m: resamples if m == primary else metric_resamples for m in metrics}
    n = len(next(iter(model.values())))
    points: dict[str, list[float]] = {m: [] for m in metrics}
    sampled: dict[str, list[NDArray[np.float64]]] = {m: [] for m in metrics}
    wrong: NDArray[np.bool_] | None = None
    everything = np.arange(n)
    with sklearn.config_context(skip_parameter_validation=True, assume_finite=True):
        for frame in model.values():
            singles, (grouped, suite) = statistics(spec, protocol, frame, metrics)
            for m, statistic in singles.items():
                points[m].append(statistic(everything))
                sampled[m].append(draws(statistic, n, resamples=count[m]))
            if grouped:
                whole = suite(everything)
                values = _grouped(
                    suite, grouped, n, min(max(count[m] for m in grouped), SLOW_RESAMPLES)
                )
                for m in grouped:
                    points[m].append(whole[m])
                    sampled[m].append(values[m][: count[m]])
            failed = _failed(frame)
            if failed is not None:
                wrong = failed if wrong is None else wrong & failed
    images = {}
    if protocol == "retrieval" or spec.kind in MASKED:
        for m in metrics:
            seeded = np.array([f[m].to_numpy(dtype=float) for f in model.values()])
            finite = np.isfinite(seeded)
            total = np.where(finite, seeded, 0.0).sum(axis=0)
            defined = finite.sum(axis=0)
            images[m] = np.where(defined > 0, total / np.maximum(defined, 1), np.nan)
    return Part(points, sampled, images, wrong)


def combine(
    parts: Sequence[Part], metrics: Sequence[str], n: int
) -> tuple[dict[str, Measured], float, NDArray[np.bool_] | None]:
    """Measurements of every model of a setting from their parts, in the order of `parts`.

    Args:
        parts: Part of every model.
        metrics: Metrics of the setting, the primary one first.
        n: Number of shared images.

    Returns:
        The measurement of every metric, the primary one first, the share of images that every
        model gets wrong with every seed, NaN when the records do not tell, and whether each
        model gets each image wrong with every seed, None unless the records of every model tell.
    """
    widest = max(len(part.points[metrics[0]]) for part in parts)
    measured = {}
    for m in metrics:
        points = np.full((len(parts), widest), np.nan)
        for row, part in enumerate(parts):
            points[row, : len(part.points[m])] = part.points[m]
        length = min(len(d) for part in parts for d in part.sampled[m])
        stacked = np.array(
            [np.mean([d[:length] for d in part.sampled[m]], axis=0) for part in parts]
        )
        images = np.array([part.images[m] for part in parts]) if m in parts[0].images else None
        measured[m] = Measured(np.nanmean(points, axis=1), stacked, points, images)
    judged = [part.wrong for part in parts if part.wrong is not None]
    if not judged:
        return measured, float("nan"), None
    wrong = np.logical_and.reduce(judged) if len(judged) > 1 else judged[0]
    every = np.array(judged) if len(judged) == len(parts) else None
    return measured, float(np.mean(wrong)) if n else float("nan"), every


def measure(
    spec: TaskSpec,
    protocol: str,
    primary: str,
    records: Sequence[Records],
    *,
    resamples: int = RESAMPLES,
    metric_resamples: int = METRIC_RESAMPLES,
) -> tuple[dict[str, Measured], float]:
    """Every metric of every model on shared resamples of the test images.

    Args:
        spec: Task of the records.
        protocol: Protocol of the records.
        primary: Primary metric, which receives `resamples` resamples.
        records: Records of every model, aligned on the same images in the same order.
        resamples: Resamples of the primary metric.
        metric_resamples: Resamples of the other metrics.

    Returns:
        The measurement of every metric, the primary one first, and the share of images that
        every model gets wrong with every seed, NaN when the records do not tell.
    """
    parts = [
        measure_model(
            spec, protocol, primary, model, resamples=resamples, metric_resamples=metric_resamples
        )
        for model in records
    ]
    n = len(next(iter(records[0].values())))
    measured, hard, _ = combine(parts, _metrics(spec, protocol, primary, records[0]), n)
    return measured, hard


def _grouped(
    suite: Callable[[NDArray[np.intp]], dict[str, float]],
    names: Sequence[str],
    n: int,
    resamples: int,
) -> dict[str, NDArray[np.float64]]:
    """Values of grouped metrics on the shared resamples, one suite call per resample."""
    values = {m: np.empty(resamples) for m in names}
    position = 0
    for rows in index_rows(n, resamples):
        for index in rows:
            result = suite(index)
            for m in names:
                values[m][position] = result[m]
            position += 1
    return values


def _failed(frame: pd.DataFrame) -> NDArray[np.bool_] | None:
    """Whether each image is wrong, from its correctness or its nearest neighbour, if recorded."""
    if "correct" in frame.columns:
        return np.asarray(~frame["correct"].astype(bool).to_numpy(), dtype=bool)
    if "precision_at_1" in frame.columns:
        return np.asarray(frame["precision_at_1"].to_numpy(dtype=float) == 0, dtype=bool)
    return None


def holm(p_values: Sequence[float], alpha: float = ALPHA) -> NDArray[np.bool_]:
    """Rejections of Holm's step down procedure, valid under any dependence.

    Args:
        p_values: P value of every hypothesis.
        alpha: Family wise error rate.

    Returns:
        Whether each hypothesis is rejected.
    """
    p = np.asarray(p_values, dtype=float)
    rejected = np.zeros(len(p), dtype=bool)
    for rank, position in enumerate(np.argsort(p, kind="stable")):
        if not p[position] <= alpha / (len(p) - rank):
            break
        rejected[position] = True
    return rejected


def benjamini_hochberg(p_values: Sequence[float], alpha: float = ALPHA) -> NDArray[np.bool_]:
    """Rejections of the step up procedure of Benjamini and Hochberg.

    It bounds the false discovery rate rather than the family wise error rate, and is reported
    beside Holm's correction as a sensitivity analysis.

    Args:
        p_values: P value of every hypothesis, NaN never rejected.
        alpha: False discovery rate.

    Returns:
        Whether each hypothesis is rejected.
    """
    p = np.asarray(p_values, dtype=float)
    rejected = np.zeros(len(p), dtype=bool)
    finite = np.flatnonzero(np.isfinite(p))
    if len(finite) == 0:
        return rejected
    order = finite[np.argsort(p[finite], kind="stable")]
    passing = np.flatnonzero(p[order] <= alpha * np.arange(1, len(p) + 1)[: len(order)] / len(p))
    if len(passing):
        rejected[order[: passing[-1] + 1]] = True
    return rejected


def _normal_check(
    differences: Sequence[NDArray[np.float64]], p_values: Sequence[float]
) -> dict[str, object]:
    """How well the normal p values of the paired bootstrap match the counted ones.

    Where at least one resample falls on the far side of zero, the counted p value is above its
    floor and can be compared with the normal one. The share of these pairs on which both agree
    about significance at `ALPHA`, and the median absolute skewness of the paired differences,
    show how far the normal approximation can be trusted in a setting.

    Args:
        differences: Paired resampled differences of every pair.
        p_values: Normal p value of every pair.

    Returns:
        The number of pairs compared, their agreement and the median absolute skewness.
    """
    agree = []
    for d, p in zip(differences, p_values, strict=True):
        if len(d) and min(int((d <= 0).sum()), int((d >= 0).sum())) > 0 and math.isfinite(p):
            agree.append((p <= ALPHA) == (_counted_p(d) <= ALPHA))
    skews = [abs(float(skew(d))) for d in differences if len(d) > 2 and np.std(d) > 0]
    return {
        "p_checked": len(agree),
        "p_agreement": float(np.mean(agree)) if agree else float("nan"),
        "skewness": float(np.median(skews)) if skews else float("nan"),
    }


def _difference(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    """Paired resampled difference, keeping the resamples where both values are finite."""
    d = a - b
    return d[np.isfinite(d)]


def _normal_p(estimate: float, error: float, *, one_sided: bool = False) -> float:
    """P value of a zero difference from a normal estimate and its standard error.

    Args:
        estimate: Estimated difference.
        error: Standard error of the estimate.
        one_sided: Whether to test only for a positive difference.

    Returns:
        The p value, NaN when either input is undefined.
    """
    if not (math.isfinite(estimate) and math.isfinite(error)):
        return float("nan")
    if error <= 0:
        if one_sided:
            return 0.0 if estimate > 0 else 1.0
        return 1.0 if estimate == 0 else 0.0
    z = estimate / error
    if one_sided:
        return 0.5 * math.erfc(z / math.sqrt(2))
    return math.erfc(abs(z) / math.sqrt(2))


def _counted_p(d: NDArray[np.float64]) -> float:
    """Two sided percentile bootstrap p value of a zero difference, never below 2 / (B + 1)."""
    if len(d) == 0:
        return float("nan")
    tail = min(int((d <= 0).sum()), int((d >= 0).sum()))
    return min(1.0, 2 * (tail + 1) / (len(d) + 1))


def _p_value(d: NDArray[np.float64], estimate: float) -> float:
    """Two sided p value of a zero difference from its paired bootstrap standard error.

    Counting the resamples on either side of zero cannot give a p value below 2 / (B + 1), which
    with B = 1000 is above what Holm's correction asks of the first of a few hundred pairs, so no
    pair could ever be resolved. The difference on all images over the standard deviation of its
    paired resamples is read on the normal distribution instead, which has no such floor.

    Args:
        d: Paired resampled differences.
        estimate: Difference on all images.

    Returns:
        The p value, NaN without resamples.
    """
    if len(d) < 2:
        return float("nan")
    return _normal_p(estimate, float(np.std(d, ddof=1)))


def _patterns(n: int, flips: int) -> NDArray[np.int8]:
    """Random sign patterns of `n` differences, drawn in the blocks `sign_flip` has always used.

    The generator restarts from the same seed for every test, so every test of `n` differences
    sees the same patterns. They are kept for the last few sizes, which lets every pair of models
    of a setting share them.
    """
    key = (n, flips)
    if key not in _PATTERNS:
        rng = np.random.default_rng(0)
        rows = max(1, 4_000_000 // n)
        blocks, drawn = [], 0
        while drawn < flips:
            block = min(rows, flips - drawn)
            blocks.append(rng.integers(0, 2, (block, n), dtype=np.int8))
            drawn += block
        if len(_PATTERNS) >= 2:
            _PATTERNS.pop(next(iter(_PATTERNS)))
        _PATTERNS[key] = np.concatenate(blocks)
    return _PATTERNS[key]


_PATTERNS: dict[tuple[int, int], NDArray[np.int8]] = {}
"""Sign patterns by number of differences and of patterns, the last two sizes only."""

_P_VALUES: dict[tuple[bytes, bool, int], float] = {}
"""P values of the sign flip tests already run, by differences, sidedness and patterns."""


def forget_tests() -> None:
    """Drop the remembered sign flip p values and patterns."""
    _P_VALUES.clear()
    _PATTERNS.clear()


def sign_flips(
    differences: Sequence[NDArray[np.float64]], *, one_sided: bool = False, flips: int = FLIPS
) -> list[float]:
    """P values of the paired sign flip permutation test of a zero mean difference, for many pairs.

    Under the null hypothesis each paired difference is as likely to have either sign, so the
    observed sum is compared with the sums under every pattern of signs. Every pattern is
    enumerated up to `EXACT_FLIPS` differences, which makes the test exact, and `flips` patterns
    are drawn beyond, the observed one counting as one of them. Undefined differences are left out.

    Pairs with as many defined differences share the same patterns, so their sums come from one
    matrix product, and a test already run on the same differences is not run again until
    `forget_tests` is called. Neither changes any p value.

    Args:
        differences: Difference of two models on every image, one array per pair.
        one_sided: Whether to test only for a positive mean difference.
        flips: Sign patterns drawn when they are too many to enumerate.

    Returns:
        The p value of every pair, NaN for a pair without any defined difference.
    """
    out = [float("nan")] * len(differences)
    pending: dict[int, list[tuple[int, NDArray[np.float64], tuple[bytes, bool, int]]]] = {}
    for index, values in enumerate(differences):
        d = np.ascontiguousarray(values[np.isfinite(values)], dtype=np.float64)
        if len(d) == 0:
            continue
        key = (d.tobytes(), one_sided, flips)
        if key in _P_VALUES:
            out[index] = _P_VALUES[key]
        else:
            pending.setdefault(len(d), []).append((index, d, key))
    for n, group in pending.items():
        matrix = np.stack([d for _, d, _ in group], axis=1)
        observed = matrix.sum(axis=0)
        tolerance = 1e-9 * np.maximum(1.0, np.abs(matrix).sum(axis=0))
        threshold = observed - tolerance if one_sided else np.abs(observed) - tolerance

        def extreme(
            sums: NDArray[np.float64], threshold: NDArray[np.float64] = threshold
        ) -> NDArray[np.int64]:
            values = sums if one_sided else np.abs(sums)
            return (values >= threshold).sum(axis=0)

        if n <= EXACT_FLIPS:
            patterns = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
            p_values = extreme((2.0 * patterns - 1.0) @ matrix) / 2**n
        else:
            signs = _patterns(n, flips)
            rows = max(1, 4_000_000 // n)
            count = np.zeros(len(group), dtype=np.int64)
            for start in range(0, flips, rows):
                count += extreme((2.0 * signs[start : start + rows] - 1.0) @ matrix)
            p_values = (count + 1) / (flips + 1)
            # No drawn pattern reaches the observed sum, so the p value is only known to lie below
            # 1 / (flips + 1). The sum under random signs has variance sum(d**2) and is close to
            # normal at these sizes, whose tail places it below that floor.
            for column in np.flatnonzero(count == 0):
                spread = math.sqrt(float(np.square(matrix[:, column]).sum()))
                tail = _normal_p(float(observed[column]), spread, one_sided=one_sided)
                p_values[column] = min(p_values[column], tail)
        for (index, _, key), p in zip(group, p_values, strict=True):
            out[index] = _P_VALUES[key] = float(p)
    return out


def sign_flip(
    differences: NDArray[np.float64], *, one_sided: bool = False, flips: int = FLIPS
) -> float:
    """P value of the paired sign flip permutation test of a zero mean difference.

    Args:
        differences: Difference of two models on every image.
        one_sided: Whether to test only for a positive mean difference.
        flips: Sign patterns drawn when they are too many to enumerate.

    Returns:
        The p value, NaN without any defined difference, as `sign_flips` gives it.
    """
    return sign_flips([differences], one_sided=one_sided, flips=flips)[0]


def _p_values(
    pairs: Sequence[tuple[int, int]],
    points: NDArray[np.float64],
    sampled: NDArray[np.float64],
    images: NDArray[np.float64] | None,
) -> list[float]:
    """Two sided p value of every pair, by sign flips over images or by the paired bootstrap."""
    if images is not None:
        return sign_flips([images[i] - images[j] for i, j in pairs])
    return [
        _p_value(_difference(sampled[i], sampled[j]), float(points[i] - points[j]))
        for i, j in pairs
    ]


def flags(
    points: NDArray[np.float64],
    sampled: NDArray[np.float64],
    pretrained: NDArray[np.bool_],
    rope: float,
    best: float,
    images: NDArray[np.float64] | None = None,
) -> dict[str, object]:
    """Resolvability, saturation and floor of one setting, from oriented values.

    Args:
        points: Value of every model on all images, larger being better.
        sampled: Value of every model on every shared resample, oriented the same way.
        pretrained: Whether each model belongs to the pool.
        rope: Half width of the region of practical equivalence.
        best: Ideal value of the metric in the same orientation, NaN when unknown.
        images: Value of every model on every image, oriented the same way, for a metric that
            is a mean over images, whose tests are then sign flip tests.

    Returns:
        The values of the task ratings that depend on the pool, indices of models included.
    """
    pool = np.flatnonzero(pretrained)
    references = np.flatnonzero(~pretrained)
    out: dict[str, object] = {
        "best_index": -1,
        "pairs": 0,
        "resolved_pairs": 0,
        "resolved_pairs_bh": 0,
        "p_checked": 0,
        "p_agreement": float("nan"),
        "skewness": float("nan"),
        "mde": float("nan"),
        "status": "",
        "saturation": float("nan"),
        "ceiling_bound": None,
        "floor_index": -1,
        "floor_gap": float("nan"),
        "floor_lower": float("nan"),
        "floor_level": None,
        "floor_normalised": float("nan"),
        "above_floor": 0,
        "p_rank1": float("nan"),
        "snr": float("nan"),
    }
    if len(pool) == 0:
        return out
    top = int(pool[np.argmax(points[pool])])
    out["best_index"] = top
    finite = sampled[top][np.isfinite(sampled[top])]
    if np.isfinite(best) and len(finite):
        high = np.percentile(finite, 100 * (1 - ALPHA / 2))
        out["ceiling_bound"] = bool(high >= best - 1e-12)
    if len(pool) >= 2:
        pairs = [(int(i), int(j)) for i, j in combinations(pool, 2)]
        differences = [_difference(sampled[i], sampled[j]) for i, j in pairs]
        errors = np.array([np.std(d, ddof=1) for d in differences])
        p_values = _p_values(pairs, points, sampled, images)
        rejected = holm(p_values)
        out["resolved_pairs_bh"] = int(benjamini_hochberg(p_values).sum())
        if images is None:
            out.update(_normal_check(differences, p_values))
        inside = all(
            np.all(np.abs(np.percentile(d, [100 * ALPHA, 100 * (1 - ALPHA)])) <= rope)
            for d in differences
        )
        mde = POWER_FACTOR * float(np.median(errors))
        out["pairs"], out["resolved_pairs"], out["mde"] = len(pairs), int(rejected.sum()), mde
        if rejected.any():
            out["status"] = "resolved"
        elif inside:
            out["status"] = "equivalent"
        elif mde > rope:
            out["status"] = "underpowered"
        else:
            out["status"] = "inconclusive"
        order = pool[np.argsort(-points[pool], kind="stable")]
        last = int(order[min(TOP_K, len(order)) - 1])
        gap = points[top] - points[last]
        error = float(np.std(_difference(sampled[top], sampled[last]), ddof=1))
        out["saturation"] = math.exp(-((gap / error) ** 2)) if error > 0 else float(gap == 0)
        finite = np.isfinite(sampled[pool]).all(axis=0)
        leaders = pool[np.argmax(sampled[pool][:, finite], axis=0)]
        out["p_rank1"] = float(np.mean(leaders == top)) if finite.any() else float("nan")
        spread = float(points[pool].max() - points[pool].min())
        median = float(np.median(errors))
        out["snr"] = spread / median if median > 0 else float("nan")
    if len(references):
        floor = int(references[np.argmax(points[references])])
        lower = [
            np.percentile(d, 100 * ALPHA) if len(d) else np.nan
            for d in (_difference(sampled[i], sampled[floor]) for i in pool)
        ]
        out["floor_index"] = floor
        out["floor_gap"] = float(points[top] - points[floor])
        bound = float(lower[int(np.flatnonzero(pool == top)[0])])
        out["floor_lower"] = bound
        if images is None:
            above = np.array(lower) > 0
        else:
            above = (
                np.array(sign_flips([images[i] - images[floor] for i in pool], one_sided=True))
                <= ALPHA
            )
        out["floor_level"] = not bool(above[int(np.flatnonzero(pool == top)[0])])
        out["above_floor"] = int(above.sum())
        room = best - points[floor]
        if np.isfinite(room) and room > 0:
            out["floor_normalised"] = float((points[top] - points[floor]) / room)
    return out


VERDICTS = ("status", "saturated", "ceiling_bound", "floor_level")
"""Flags whose change on dropping one encoder makes a setting pool sensitive."""


def _verdicts(values: Mapping[str, object]) -> dict[str, object]:
    """Flags of a setting compared when encoders are dropped, None or empty when undefined."""
    saturation = float(str(values["saturation"]))
    return {
        "status": values["status"],
        "saturated": None if math.isnan(saturation) else saturation >= SATURATED,
        "ceiling_bound": values["ceiling_bound"],
        "floor_level": values["floor_level"],
    }


def rate_setting(setting: Setting, rope_fraction: float = ROPE_FRACTION) -> dict[str, object]:
    """Task rating of one setting from its primary metric.

    Args:
        setting: Measurements of the setting.
        rope_fraction: Half width of the region of practical equivalence over the metric range.

    Returns:
        One row of the task ratings, without the columns set across settings.
    """
    measured = setting.metrics[setting.primary]
    sign = 1.0 if _higher(setting.primary) else -1.0
    rope = rope_fraction * metric_range(setting.primary, setting.kind, setting.n_classes)
    best = sign * ideal(setting.primary)
    points, sampled = sign * measured.points, sign * measured.draws
    images = None if measured.images is None else sign * measured.images
    values = flags(points, sampled, setting.pretrained, rope, best, images)
    reference = _verdicts(values)
    changed = []
    for dropped in range(len(setting.models)):
        keep = np.arange(len(setting.models)) != dropped
        kept = None if images is None else images[keep]
        other = _verdicts(
            flags(points[keep], sampled[keep], setting.pretrained[keep], rope, best, kept)
        )
        if any(
            other[k] not in (None, "")
            and reference[k] not in (None, "")
            and other[k] != reference[k]
            for k in VERDICTS
        ):
            changed.append(setting.models[dropped])
    top, floor = int(str(values["best_index"])), int(str(values["floor_index"]))
    saturation = float(str(values["saturation"]))
    return {
        "task": setting.task,
        "protocol": setting.protocol,
        "family": setting.family,
        "primary_metric": setting.primary,
        "n": setting.n,
        "small": setting.n < SMALL,
        "pool": " ".join(np.array(setting.models)[setting.pretrained]),
        "references": " ".join(np.array(setting.models)[~setting.pretrained]),
        "rope": rope,
        "best_model": setting.models[top] if top >= 0 else "",
        "best": float(measured.points[top]) if top >= 0 else float("nan"),
        "pairs": values["pairs"],
        "resolved_pairs": values["resolved_pairs"],
        "resolved_pairs_bh": values["resolved_pairs_bh"],
        "p_checked": values["p_checked"],
        "p_agreement": values["p_agreement"],
        "skewness": values["skewness"],
        "mde": values["mde"],
        "status": values["status"],
        "saturation": saturation,
        "saturated": None if math.isnan(saturation) else saturation >= SATURATED,
        "ceiling_bound": values["ceiling_bound"],
        "floor_model": setting.models[floor] if floor >= 0 else "",
        "floor_gap": values["floor_gap"],
        "floor_lower": values["floor_lower"],
        "floor_level": values["floor_level"],
        "floor_normalised": values["floor_normalised"],
        "above_floor": values["above_floor"],
        "p_rank1": values["p_rank1"],
        "snr": values["snr"],
        "pool_sensitive": bool(changed),
        "sensitive_to": " ".join(changed),
        "hard_share": setting.hard_share,
        "registry_version": setting.version,
    }


def rate_tasks(settings: Sequence[Setting], rope_fraction: float = ROPE_FRACTION) -> pd.DataFrame:
    """Task ratings of every setting, with the main protocol and the core subset marked.

    A setting belongs to the core subset when it is the main protocol of its task, is resolved
    or equivalent, and is neither small, floor level, saturated nor ceiling bound.

    Args:
        settings: Measured settings.
        rope_fraction: Half width of the region of practical equivalence over the metric range.

    Returns:
        One row per setting with the columns of `TASK_COLUMNS`, sorted by task and protocol.
    """
    rows = []
    for setting in settings:
        rows.append(rate_setting(setting, rope_fraction))
        forget_tests()
    table = pd.DataFrame(
        rows, columns=[c for c in TASK_COLUMNS if c not in ("snr_rank", "main", "core")]
    )
    table["snr_rank"] = table["snr"].rank(ascending=False, method="min")
    table["main"] = False
    for _, group in table.groupby("task"):
        present = [p for p in MAIN if p in set(group["protocol"])]
        if present:
            table.loc[group.index[group["protocol"] == present[0]], "main"] = True
    table["core"] = (
        table["main"]
        & table["status"].isin(["resolved", "equivalent"])
        & ~table["small"].astype(bool)
        & (table["floor_level"] != True)  # noqa: E712
        & (table["saturated"] != True)  # noqa: E712
        & (table["ceiling_bound"] != True)  # noqa: E712
    )
    return table[TASK_COLUMNS].sort_values(["task", "protocol"], ignore_index=True)


@dataclass
class _Tally:
    """Running counts of the meta evaluation of one metric in one family."""

    settings: int = 0
    pairs: int = 0
    resolved: int = 0
    swaps: list[float] = field(default_factory=list)
    reliabilities: list[float] = field(default_factory=list)


def icc(seeds: NDArray[np.float64]) -> float:
    """Intraclass correlation ICC(1,k) of models over seeds, from the one way analysis of variance.

    Args:
        seeds: Value of every model under every seed, of shape `(M, S)`, without NaN.

    Returns:
        `(MSB - MSW) / MSB`, NaN with fewer than two models or seeds or without spread between
        models.
    """
    models, k = seeds.shape
    if models < 2 or k < 2:
        return float("nan")
    between = k * float(np.var(seeds.mean(axis=1), ddof=1))
    within = float(np.mean(np.var(seeds, axis=1, ddof=1)))
    return (between - within) / between if between > 0 else float("nan")


def rate_metrics(
    settings: Sequence[Setting], min_encoders: int = MIN_ENCODERS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Metric ratings pooled over the settings of every family.

    The primary metric of a family is the most common primary metric of its settings. It is
    dominated by a metric of its cluster with more discriminative power, a lower swap rate and a
    seed reliability that is at least as high or undefined for either. The proposed secondary
    metric is the most discriminative metric outside its cluster. Tau, the clusters, dominance
    and the secondary are left undefined for a family whose largest pool of pretrained encoders
    is smaller than `min_encoders`, while the agreement table still reports tau.

    Args:
        settings: Measured settings.
        min_encoders: Pretrained encoders the largest pool of a family needs for tau and the
            choices built on it.

    Returns:
        The metric ratings with the columns of `METRIC_COLUMNS`, and the agreement table with one
        row per family and pair of metrics giving the pooled Kendall tau and the number of pairs
        of encoders behind it.
    """
    rows, agreement = [], []
    families: dict[str, list[Setting]] = {}
    for setting in settings:
        families.setdefault(setting.family, []).append(setting)
    for name, members in sorted(families.items()):
        primary = Counter(s.primary for s in members).most_common(1)[0][0]
        tallies: dict[str, _Tally] = {}
        verdicts: list[tuple[int, dict[str, NDArray[np.float64]]]] = []
        largest = 0
        for setting in members:
            pool = np.flatnonzero(setting.pretrained)
            largest = max(largest, len(pool))
            if len(pool) < 2:
                continue
            pairs = [(int(i), int(j)) for i, j in combinations(pool, 2)]
            signs = {}
            for metric, measured in setting.metrics.items():
                if not np.isfinite(measured.points[pool]).all():
                    continue
                _tally(tallies.setdefault(metric, _Tally()), measured, pool, pairs)
                oriented = (1.0 if _higher(metric) else -1.0) * measured.points
                signs[metric] = np.array([np.sign(oriented[i] - oriented[j]) for i, j in pairs])
            verdicts.append((len(pairs), signs))
        metrics = sorted(tallies, key=lambda m: (m != primary, m))
        tau = _agreement(metrics, verdicts)
        for a, b in combinations(metrics, 2):
            value, count = tau[(a, b)]
            agreement.append(
                {"family": name, "metric_a": a, "metric_b": b, "tau": value, "pairs": count}
            )
        clusters = _clusters(metrics, tau)
        table = {m: _summary(tallies[m]) for m in metrics}
        enough = largest >= min_encoders
        for m in metrics:
            head = m == primary
            known = enough and primary in tallies
            rows.append(
                {
                    "family": name,
                    "metric": m,
                    "primary": head,
                    "settings": tallies[m].settings,
                    "pairs": tallies[m].pairs,
                    **table[m],
                    "tau_primary": tau[(m, primary)][0] if known else float("nan"),
                    "cluster": clusters[m] if enough else float("nan"),
                    "dominated_by": " ".join(_dominating(m, table, clusters))
                    if head and enough
                    else "",
                    "secondary": _secondary(m, table, clusters) if head and enough else "",
                    "validity": VALIDITY.get(m, "") if head else "",
                }
            )
    return pd.DataFrame(rows, columns=METRIC_COLUMNS), pd.DataFrame(
        agreement, columns=["family", "metric_a", "metric_b", "tau", "pairs"]
    )


def _tally(
    tally: _Tally, measured: Measured, pool: NDArray[np.intp], pairs: Sequence[tuple[int, int]]
) -> None:
    """Add the pairs of one setting to the counts of a metric.

    A swap is a resample whose difference has the opposite sign to the difference on all images,
    and a resample without difference counts as half a swap.
    """
    tally.settings += 1
    tally.pairs += len(pairs)
    differences = [_difference(measured.draws[i], measured.draws[j]) for i, j in pairs]
    tally.resolved += int(
        holm(_p_values(pairs, measured.points, measured.draws, measured.images)).sum()
    )
    for (i, j), d in zip(pairs, differences, strict=True):
        gap = float(np.sign(measured.points[i] - measured.points[j]))
        if gap != 0 and len(d):
            tally.swaps.append(float(np.mean(np.sign(d) == -gap) + 0.5 * np.mean(d == 0)))
    seeds = measured.seeds[pool]
    tally.reliabilities.append(icc(seeds[:, np.isfinite(seeds).all(axis=0)]))


def _summary(tally: _Tally) -> dict[str, float]:
    """Discriminative power, swap rate and median seed reliability of a metric."""
    reliable = [r for r in tally.reliabilities if np.isfinite(r)]
    return {
        "discriminative_power": tally.resolved / tally.pairs if tally.pairs else float("nan"),
        "swap_rate": float(np.mean(tally.swaps)) if tally.swaps else float("nan"),
        "seed_reliability": float(np.median(reliable)) if reliable else float("nan"),
    }


def _agreement(
    metrics: Sequence[str], verdicts: Sequence[tuple[int, Mapping[str, NDArray[np.float64]]]]
) -> dict[tuple[str, str], tuple[float, int]]:
    """Pooled Kendall tau between the pairwise verdicts of every two metrics.

    Over the pairs of encoders that both metrics judge, it is the number of concordant minus
    discordant verdicts over the number of pairs, ties counting as neither.

    Args:
        metrics: Metrics of the family.
        verdicts: Number of pairs of every setting, with the sign of every pair under each metric
            measured on that setting.

    Returns:
        The tau and the number of pairs of every ordered pair of metrics, a metric agreeing with
        itself at 1, and NaN for pairs never judged together.
    """
    tau = {}
    for a in metrics:
        for b in metrics:
            products = [signs[a] * signs[b] for _, signs in verdicts if a in signs and b in signs]
            joined = np.concatenate(products) if products else np.zeros(0)
            value = float(joined.sum() / len(joined)) if len(joined) else float("nan")
            tau[(a, b)] = (value, len(joined))
    return tau


def _clusters(
    metrics: Sequence[str], tau: Mapping[tuple[str, str], tuple[float, int]]
) -> dict[str, int]:
    """Clusters of metrics agreeing at `AGREEING`, by average linkage on one minus tau.

    Pairs never judged together are as far apart as unrelated metrics, at distance one.
    """
    if len(metrics) < 2:
        return dict.fromkeys(metrics, 1)
    distance = np.array(
        [[0.0 if a == b else 1.0 - np.nan_to_num(tau[(a, b)][0]) for b in metrics] for a in metrics]
    )
    labels = fcluster(
        linkage(squareform(distance, checks=False), method="average"),
        t=1 - AGREEING + 1e-9,
        criterion="distance",
    )
    return {m: int(label) for m, label in zip(metrics, labels, strict=True)}


def _dominating(
    metric: str, table: Mapping[str, Mapping[str, float]], clusters: Mapping[str, int]
) -> list[str]:
    """Metrics of the cluster of `metric` beating it on power, stability and reliability."""
    own = table[metric]
    found = []
    for other, values in table.items():
        if other == metric or clusters[other] != clusters[metric]:
            continue
        reliability = values["seed_reliability"], own["seed_reliability"]
        if (
            values["discriminative_power"] > own["discriminative_power"]
            and values["swap_rate"] < own["swap_rate"]
            and (not all(np.isfinite(reliability)) or reliability[0] >= reliability[1])
        ):
            found.append(other)
    return found


def _secondary(
    metric: str, table: Mapping[str, Mapping[str, float]], clusters: Mapping[str, int]
) -> str:
    """Most discriminative metric outside the cluster of `metric`, the more stable among ties."""
    outside = [m for m in table if clusters[m] != clusters[metric]]
    outside = [m for m in outside if np.isfinite(table[m]["discriminative_power"])]
    if not outside:
        return ""
    return min(
        outside,
        key=lambda m: (
            -table[m]["discriminative_power"],
            np.nan_to_num(table[m]["swap_rate"], nan=1),
        ),
    )


def backbone(model: str, input_size: int) -> str:
    """Name of a model without the suffix of its input size, which variants of it share."""
    return model.removesuffix(f"-{input_size}")


RECORDS_CACHE = ".ratings-cache"
"""Folder in the root of the per image results that keeps the full budget rows of each file."""

_cache_root: Path | None = None

WARM_WORKERS = 6
"""Most processes parsing records files at once, as the largest takes over 2 GB to parse."""


def cache_records_in(folder: Path | None) -> None:
    """Keep the cached full budget rows in one folder instead of the root of each records file.

    Args:
        folder: Folder of the cache, None for `RECORDS_CACHE` in the root of each file.
    """
    global _cache_root
    _cache_root = folder


def _cache_path(path: Path) -> Path:
    """Where the full budget rows of a records file are kept."""
    name = path.name.removesuffix(".gz").removesuffix(".csv")
    root = _cache_root if _cache_root is not None else path.parent.parent / RECORDS_CACHE
    return root / path.parent.name / f"{name}.pkl.gz"


def _stamp(path: Path) -> tuple[int, int]:
    """Size and modification time of a file, which change whenever it is rewritten."""
    status = path.stat()
    return status.st_size, status.st_mtime_ns


def full_budget(path: Path) -> pd.DataFrame:
    """Full budget rows of a records file, kept in a binary cache beside the per image results.

    The text file holds every budget and seed of every protocol, and detection rows list each
    predicted box, so parsing it is slow while the ratings need only its full budget rows. These
    are kept under `RECORDS_CACHE` in the root of the file with its size and modification time,
    and read back while both still match. The cache is written only by this function on the
    machine that reads it.

    Args:
        path: Records file, plain or compressed with gzip.

    Returns:
        The rows of the full budget, as parsed from the text file.
    """
    cached = _cache_path(path)
    stamp = _stamp(path)
    if cached.exists():
        try:
            with gzip.open(cached, "rb") as handle:
                saved = pickle.load(handle)
                kept = pickle.load(handle) if saved == stamp else None
            if isinstance(kept, pd.DataFrame):
                return kept
        except (OSError, EOFError, ValueError, TypeError, pickle.UnpicklingError):
            pass  # A cache that cannot be read is rebuilt from the text file.
    frame = pd.read_csv(path, dtype={"sample_id": str}, low_memory=False)
    frame = frame[frame["budget"].astype(str) == "full"]
    cached.parent.mkdir(parents=True, exist_ok=True)
    partial_file = cached.with_suffix(".tmp")
    with gzip.open(partial_file, "wb", compresslevel=1) as handle:
        pickle.dump(stamp, handle, protocol=pickle.HIGHEST_PROTOCOL)
        pickle.dump(frame, handle, protocol=pickle.HIGHEST_PROTOCOL)
    partial_file.replace(cached)
    return frame


def _fresh(path: Path) -> bool:
    """Whether the cache of a records file still matches it, from the stamp it starts with."""
    cached = _cache_path(path)
    if not cached.exists():
        return False
    try:
        with gzip.open(cached, "rb") as handle:
            saved = pickle.load(handle)
    except (OSError, EOFError, ValueError, TypeError, pickle.UnpicklingError):
        return False
    return bool(saved == _stamp(path))


def _warm(path: Path, folder: Path | None) -> str:
    """Fill the cache of one records file in a worker, returning its path for the log."""
    cache_records_in(folder)
    full_budget(path)
    return str(path)


def warm_records(roots: Sequence[Path], workers: int) -> int:
    """Fill the cache of every records file under the roots that lacks a fresh one.

    The file read for a model is the plain one when both a plain and a compressed file exist, as
    in `read_records`, so only that one is cached.

    Args:
        roots: Folders of per image results.
        workers: Processes that parse the files, at most `WARM_WORKERS`, the files are parsed in
            this process when 0.

    Returns:
        The number of files whose cache was filled.
    """
    chosen: dict[Path, Path] = {}
    for root in roots:
        for path in sorted(root.glob("*/*.csv*")):
            if path.name.endswith((".csv", ".csv.gz")):
                key = path.parent / path.name.removesuffix(".gz")
                if key not in chosen or path.suffix == ".csv":
                    chosen[key] = path
    stale = [path for path in chosen.values() if not _fresh(path)]
    stale.sort(key=lambda path: path.stat().st_size, reverse=True)
    if workers <= 0:
        for path in stale:
            full_budget(path)
    else:
        with ProcessPoolExecutor(min(workers, WARM_WORKERS)) as pool:
            futures = [pool.submit(_warm, path, _cache_root) for path in stale]
            for done, _ in enumerate(as_completed(futures), 1):
                if done % 100 == 0 or done == len(stale):
                    log.info("cached records", files=done, of=len(stale))
    return len(stale)


def read_records(
    roots: Sequence[Path],
    task: str,
    model: str,
    protocol: str,
    accept: Callable[[Records], bool] | None = None,
    cache: dict[Path, pd.DataFrame] | None = None,
) -> Records | None:
    """Full budget records of a model under a protocol, from the first root that holds them.

    A root may hold the file of a model plain or compressed with gzip, as the evaluation jobs leave
    it, and the plain file is read when both exist. One file holds every protocol of a model on a
    task, so a cache shared by the calls of one task lets each file be read once.

    Args:
        roots: Folders of per image results, searched in order.
        task: Task identifier.
        model: Model name, which names the file.
        protocol: Protocol whose rows are kept.
        accept: Test the records must pass, which lets a root holding records of an older run
            be passed over for one further down.
        cache: Full budget rows of the files already read, by path, filled as files are read.

    Returns:
        The records of every seed sorted by image, or None when no root holds accepted ones.
    """
    for root in roots:
        folder = root / task.replace("/", "__")
        path = next(
            (p for p in (folder / f"{model}.csv", folder / f"{model}.csv.gz") if p.exists()), None
        )
        if path is None:
            continue
        if cache is not None and path in cache:
            full = cache[path]
        else:
            full = full_budget(path)
            if cache is not None:
                cache[path] = full
        frame = full[full["protocol"] == protocol]
        if len(frame):
            records = {
                int(str(seed)): group.sort_values("sample_id", ignore_index=True)
                for seed, group in frame.groupby("seed", sort=True)
            }
            if accept is None or accept(records):
                return records
    return None


def agrees(
    spec: TaskSpec,
    protocol: str,
    primary: str,
    expected: float,
    records: Records,
    tolerance: float = AGREEMENT,
) -> bool:
    """Whether records reproduce the score of their leaderboard row.

    Records left by an earlier run of the same model under the same name hold other predictions,
    and the score they give tells them apart from those of the current row.

    Args:
        spec: Task of the records.
        protocol: Protocol of the records.
        primary: Primary metric of the row.
        expected: Score of the row, the mean of the primary metric over seeds.
        records: Records of every seed.
        tolerance: Largest accepted absolute difference.

    Returns:
        True when the mean over seeds of the primary metric on the records matches the row, and
        False for detection records written before the matches were kept, which cannot tell.
    """
    if spec.kind is TaskKind.DETECTION and any(
        column not in frame.columns for frame in records.values() for column in DETECTION_COLUMNS
    ):
        log.warning("detection records lack the matches", task=spec.id, protocol=protocol)
        return False
    values = []
    for frame in records.values():
        singles, (_, suite) = statistics(spec, protocol, frame, [primary])
        everything = np.arange(len(frame))
        values.append(
            singles[primary](everything) if primary in singles else suite(everything)[primary]
        )
    found = float(np.mean(values))
    if abs(found - expected) > tolerance:
        log.info("records disagree", task=spec.id, protocol=protocol, found=found, score=expected)
        return False
    return True


def _align(records: Mapping[str, Records]) -> tuple[dict[str, Records], int]:
    """Records restricted to the images that every model and seed holds."""
    shared = set.intersection(
        *(set(frame["sample_id"]) for model in records.values() for frame in model.values())
    )
    aligned = {
        name: {
            seed: frame[frame["sample_id"].isin(shared)].reset_index(drop=True)
            for seed, frame in model.items()
        }
        for name, model in records.items()
    }
    return aligned, len(shared)


@dataclass
class Job:
    """Everything needed to measure one setting in a worker process.

    Attributes:
        spec: Task specification.
        protocol: Protocol name.
        primary: Primary metric.
        models: Model names.
        pretrained: Whether each model is pretrained on some data.
        records: Aligned records of every model.
        n: Number of shared images.
        version: Registry versions of the leaderboard rows.
        resamples: Resamples of the primary metric.
        metric_resamples: Resamples of the other metrics.
    """

    spec: TaskSpec
    protocol: str
    primary: str
    models: list[str]
    pretrained: NDArray[np.bool_]
    records: list[Records]
    n: int
    version: str
    resamples: int
    metric_resamples: int


def jobs(
    board: pd.DataFrame,
    specs: Mapping[str, TaskSpec],
    roots: Sequence[Path],
    *,
    resamples: int = RESAMPLES,
    metric_resamples: int = METRIC_RESAMPLES,
) -> list[Job]:
    """Settings of the current full budget leaderboard rows whose records are available.

    Of variants of a model at several input sizes, the best on the leaderboard is kept. Models
    without records are left out with a warning, and so are settings left with fewer than two
    models, which includes detection settings whose records lack the matches.

    Args:
        board: Leaderboard table.
        specs: Task specifications by identifier.
        roots: Folders of per image results, searched in order.
        resamples: Resamples of the primary metric.
        metric_resamples: Resamples of the other metrics.

    Returns:
        One job per setting, sorted by task and protocol.
    """
    if "current" in board.columns:
        board = board[board["current"].astype(bool)]
    rows = board[(board["budget"].astype(str) == "full") & board["score"].notna()]
    found = []
    cache: dict[Path, pd.DataFrame] = {}
    current = None
    for (task, protocol), group in rows.groupby(["task", "protocol"], sort=True):
        if task != current:
            cache.clear()
            current = task
        if task not in specs:
            log.warning("skipping unregistered task", task=task)
            continue
        primary = str(group["primary_metric"].iloc[0])
        sign = 1.0 if _higher(primary) else -1.0
        group = group.assign(
            key=[
                backbone(m, int(s))
                for m, s in zip(group["model"], group["input_size"], strict=True)
            ],
            oriented=sign * group["score"],
        )
        kept = group.sort_values("oriented", ascending=False).drop_duplicates(
            ["pretraining", "key"]
        )
        records = {}
        for model, expected in zip(kept["model"], kept["score"], strict=True):
            check = partial(agrees, specs[str(task)], str(protocol), primary, float(expected))
            read = read_records(roots, str(task), str(model), str(protocol), check, cache)
            if read is None:
                log.warning("no matching records", task=task, protocol=protocol, model=model)
            else:
                records[str(model)] = read
        if len(records) < 2:
            continue
        aligned, n = _align(records)
        if n == 0:
            log.warning("no shared images", task=task, protocol=protocol)
            continue
        models = list(aligned)
        pretraining = kept.set_index("model").loc[models, "pretraining"]
        versions = sorted(set(group.get("registry_version", pd.Series(dtype=str)).astype(str)))
        found.append(
            Job(
                spec=specs[str(task)],
                protocol=str(protocol),
                primary=primary,
                models=models,
                pretrained=(pretraining != UNTRAINED).to_numpy(),
                records=[aligned[m] for m in models],
                n=n,
                version=" ".join(versions),
                resamples=resamples,
                metric_resamples=metric_resamples,
            )
        )
    return found


def _setting(job: Job, parts: Sequence[Part]) -> Setting:
    """Measured setting of a job from the parts of its models."""
    metrics, hard, wrong = combine(
        parts, _metrics(job.spec, job.protocol, job.primary, job.records[0]), job.n
    )
    log.info("measured setting", task=job.spec.id, protocol=job.protocol, images=job.n)
    return Setting(
        task=job.spec.id,
        protocol=job.protocol,
        kind=job.spec.kind,
        n_classes=len(job.spec.classes),
        primary=job.primary,
        n=job.n,
        models=job.models,
        pretrained=job.pretrained,
        metrics=metrics,
        hard_share=hard,
        version=job.version,
        wrong=wrong,
        sample_ids=tuple(next(iter(job.records[0].values()))["sample_id"].astype(str)),
    )


def _part(job: Job, row: int) -> Part:
    """Part of one model of a job."""
    return measure_model(
        job.spec,
        job.protocol,
        job.primary,
        job.records[row],
        resamples=job.resamples,
        metric_resamples=job.metric_resamples,
    )


def run(job: Job) -> Setting:
    """Measure the setting of a job.

    Args:
        job: Setting to measure.

    Returns:
        The measured setting.
    """
    return _setting(job, [_part(job, row) for row in range(len(job.models))])


def _piece(task: tuple[TaskSpec, str, str, Records, int, int]) -> Part:
    """Part of one model sent to a worker process, with only the records of that model."""
    spec, protocol, primary, model, resamples, metric_resamples = task
    return measure_model(
        spec, protocol, primary, model, resamples=resamples, metric_resamples=metric_resamples
    )


def measure_all(work: Sequence[Job], workers: int = 0) -> list[Setting]:
    """Measure every job, in `workers` processes or in this one when zero.

    Every model of every job is a separate piece of work, so that a setting with a large test set
    spreads over the processes instead of keeping one busy after the others are done. The largest
    test sets start first, and the results do not depend on the number of processes.

    Args:
        work: Settings to measure.
        workers: Number of worker processes.

    Returns:
        The measured settings in the order of `work`.
    """
    if workers <= 0:
        return [run(job) for job in work]
    pieces = sorted(
        ((j, row) for j, job in enumerate(work) for row in range(len(job.models))),
        key=lambda key: -work[key[0]].n,
    )
    parts: dict[tuple[int, int], Part] = {}
    settings: dict[int, Setting] = {}
    with ProcessPoolExecutor(workers) as pool:
        futures = {
            pool.submit(
                _piece,
                (
                    work[j].spec,
                    work[j].protocol,
                    work[j].primary,
                    work[j].records[row],
                    work[j].resamples,
                    work[j].metric_resamples,
                ),
            ): (j, row)
            for j, row in pieces
        }
        for future in as_completed(futures):
            j, row = futures[future]
            parts[j, row] = future.result()
            job = work[j]
            if all((j, r) in parts for r in range(len(job.models))):
                settings[j] = _setting(job, [parts.pop((j, r)) for r in range(len(job.models))])
    return [settings[j] for j in range(len(work))]


def render(tasks: pd.DataFrame, metrics: pd.DataFrame) -> str:
    """Markdown summary of the ratings.

    Args:
        tasks: Task ratings from `rate_tasks`.
        metrics: Metric ratings from `rate_metrics`.

    Returns:
        The summary, with the core subset, the counts of every flag over the main protocols and
        the rating of every primary metric.
    """
    main = tasks[tasks["main"]]
    core = sorted(tasks.loc[tasks["core"], "task"])
    lines = [
        "# Task and metric ratings",
        "",
        f"Core subset, {len(core)} of {len(main)} tasks: "
        + (", ".join(f"`{t}`" for t in core) or "none")
        + ".",
        "",
        "## Main protocols",
        "",
        "| Flag | Settings |",
        "|---|---|",
    ]
    for status in ("resolved", "equivalent", "underpowered", "inconclusive"):
        lines.append(f"| {status} | {int((main['status'] == status).sum())} |")
    for flag in ("small", "saturated", "ceiling_bound", "floor_level", "pool_sensitive"):
        lines.append(f"| {flag.replace('_', ' ')} | {int((main[flag] == True).sum())} |")  # noqa: E712
    lines += [
        "",
        "## Primary metrics",
        "",
        f"Dominance and the secondary metric need a pool of {MIN_ENCODERS} pretrained encoders in "
        "some setting of the family, and read n/a until then.",
        "",
        "| Family | Metric | Power | Swaps | Reliability | Dominated by | Secondary |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in metrics[metrics["primary"]].to_dict("records"):
        lines.append(
            f"| {row['family']} | {row['metric']} | {row['discriminative_power']:.2f} | "
            f"{row['swap_rate']:.3f} | {row['seed_reliability']:.2f} | "
            f"{_choice(row['dominated_by'], row['cluster'])} | "
            f"{_choice(row['secondary'], row['cluster'])} |"
        )
    return "\n".join(lines) + "\n"


def _choice(value: object, cluster: object) -> str:
    """Text of a choice built on the clusters, n/a when the pool was too small to cluster."""
    if not isinstance(cluster, int | float) or not math.isfinite(cluster):
        return "n/a"
    return str(value) if isinstance(value, str) and value else "none"


def write(
    tasks: pd.DataFrame, metrics: pd.DataFrame, agreement: pd.DataFrame, directory: Path
) -> list[Path]:
    """Write the ratings as CSV files and their Markdown summary.

    Args:
        tasks: Task ratings.
        metrics: Metric ratings.
        agreement: Agreement between metrics.
        directory: Destination folder, created when missing.

    Returns:
        The written paths.
    """
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in (("tasks", tasks), ("metrics", metrics), ("agreement", agreement)):
        path = directory / f"{name}.csv"
        table.round(4).to_csv(path, index=False, lineterminator="\n")
        paths.append(path)
    summary = directory / "ratings.md"
    summary.write_text(render(tasks, metrics), encoding="utf-8", newline="\n")
    return [*paths, summary]


SETTINGS = "settings.pkl.gz"
"""File of the measured settings in the output folder, which the image analyses read."""


def save_settings(settings: Sequence[Setting], directory: Path) -> Path:
    """Keep the measured settings, so that later analyses need not measure them again.

    Args:
        settings: Measured settings.
        directory: Destination folder, created when missing.

    Returns:
        The written path.
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / SETTINGS
    with gzip.open(path, "wb", compresslevel=1) as stream:
        pickle.dump(list(settings), stream, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_settings(path: Path) -> list[Setting]:
    """Measured settings kept by `save_settings`.

    Args:
        path: File written by `save_settings`.

    Returns:
        The settings in their measured order.
    """
    with gzip.open(path, "rb") as stream:
        settings: list[Setting] = pickle.load(stream)
    return settings


def main(argv: list[str] | None = None) -> int:
    """Rate the tasks and metrics of the leaderboard from the per image records.

    Args:
        argv: Command line arguments without the program name, `sys.argv[1:]` when `None`.

    Returns:
        0 once the ratings are written.

    Raises:
        SystemExit: If the arguments are invalid, no leaderboard exists at the given path or no
            setting has records of two models, with status 2.
    """
    from find_those_polyps.evaluation.runner import EvaluationConfig
    from find_those_polyps.logging import configure_logging
    from find_those_polyps.registry.store import load_registry

    parser = argparse.ArgumentParser(prog="find-those-polyps ratings", description=__doc__)
    default = EvaluationConfig.model_fields["leaderboard"].default
    parser.add_argument("--leaderboard", type=Path, default=default, help=f"default {default}")
    parser.add_argument(
        "--per-image-dir",
        type=Path,
        nargs="+",
        default=[Path("results/per_image")],
        help="folders of per image results, searched in order, default results/per_image",
    )
    parser.add_argument(
        "--records-cache",
        type=Path,
        default=None,
        help=f"folder of the cached full budget records, default {RECORDS_CACHE} in each folder",
    )
    parser.add_argument("--output", type=Path, default=Path("results/ratings"))
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--metric-resamples", type=int, default=METRIC_RESAMPLES)
    parser.add_argument("--rope-fraction", type=float, default=ROPE_FRACTION)
    parser.add_argument("--workers", type=int, default=0, help="worker processes, none by default")
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    if not args.leaderboard.exists():
        parser.error(f"no leaderboard at {args.leaderboard}")
    specs = {spec.id: spec for spec in load_registry(check=False).tasks}
    cache_records_in(args.records_cache)
    warm_records(args.per_image_dir, args.workers)
    work = jobs(
        pd.read_csv(args.leaderboard),
        specs,
        args.per_image_dir,
        resamples=args.resamples,
        metric_resamples=args.metric_resamples,
    )
    if not work:
        parser.error("no setting has the records of two models")
    settings = measure_all(work, args.workers)
    tasks = rate_tasks(settings, args.rope_fraction)
    metrics, agreement = rate_metrics(settings)
    written = write(tasks, metrics, agreement, args.output)
    for path in [*written, save_settings(settings, args.output)]:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    # The imported module runs the ratings, so that the saved settings name their classes by
    # the module path and load from any other entry point.
    from find_those_polyps.evaluation import ratings

    sys.exit(ratings.main())
