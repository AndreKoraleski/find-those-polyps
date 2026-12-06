"""Bootstrap confidence intervals of a metric over the test samples.

The percentile interval of Efron and Tibshirani (1993) resamples test samples with replacement and
recomputes the statistic. It quantifies the uncertainty due to the finite test set, which the
standard deviation over seeds does not capture. Resamples on which the statistic is undefined, for
instance AUROC without a positive sample, are ignored. Agreement measures between clusterings are
inflated on every resample, since duplicated samples agree with themselves, so their interval is the
bootstrap spread centred on the estimate.

A statistic maps the indices of a resample to the value of the metric on it. It may carry the
attributes `slow`, for statistics that recompute a whole metric suite and receive fewer resamples,
`centred`, for agreement measures whose interval is centred on the estimate, and `batch`, a
function of a matrix of resamples, one per row, returning the value on every row at once. Batched
statistics draw the same resamples and give the same values, computed with array operations
instead of one call per resample.
"""

import math
import warnings
from collections.abc import Callable, Iterator, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.stats import ConstantInputWarning, rankdata, spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.metrics.cluster._expected_mutual_info_fast import (
    expected_mutual_information,
)

from find_those_polyps.metrics import score
from find_those_polyps.metrics.classification import (
    ECE_BINS,
    lrap,
    macro_ap,
    macro_auroc,
    micro_ap,
    ranked_examples,
    varying_labels,
)
from find_those_polyps.metrics.detection import (
    IOU_THRESHOLDS,
    RECALL_LEVELS,
    Matches,
    curve,
    match,
)
from find_those_polyps.tasks.schema import Target, TaskKind

RESAMPLES = 1000
"""Default number of bootstrap resamples."""
BATCH_CELLS = 1 << 24
"""Largest number of resampled indices a batched statistic receives at once."""
SLOW_RESAMPLES = 200
"""Number of resamples of statistics marked `slow`."""
LEVEL = 0.95
"""Default coverage of the confidence interval."""

Statistic = Callable[[NDArray[np.intp]], float]
"""Function mapping the sample indices of a resample to the value of a metric on it."""


def index_rows(n: int, resamples: int, seed: int = 0) -> Iterator[NDArray[np.intp]]:
    """Resamples of `n` sample indices, in blocks of at most `BATCH_CELLS` indices.

    Every row is one resample drawn with replacement. Rows come from one stream of the generator
    seeded with `seed`, so the first rows do not depend on the number of resamples.

    Args:
        n: Number of samples, positive.
        resamples: Number of resamples.
        seed: Seed of the resampling.

    Yields:
        Blocks of shape `(rows, n)` whose rows add up to `resamples`.
    """
    rng = np.random.default_rng(seed)
    rows = max(1, BATCH_CELLS // n)
    for start in range(0, resamples, rows):
        yield rng.integers(0, n, (min(rows, resamples - start), n))


def draws(
    statistic: Statistic, n: int, *, resamples: int = RESAMPLES, seed: int = 0
) -> NDArray[np.float64]:
    """Values of `statistic` on resamples of `n` samples drawn with replacement.

    The resamples depend on `n`, `resamples` and `seed` only, so statistics of different models
    on the same samples receive the same resamples and their values can be paired. The first rows
    are the same whatever the number of resamples.

    Args:
        statistic: Statistic to resample.
        n: Number of samples, positive.
        resamples: Number of resamples.
        seed: Seed of the resampling.

    Returns:
        The value on every resample, NaN where the statistic is undefined.
    """
    batch = getattr(statistic, "batch", None)
    parts = []
    for index in index_rows(n, resamples, seed):
        if batch is None:
            parts.append(np.array([statistic(row) for row in index], dtype=float))
        else:
            parts.append(np.asarray(batch(index), dtype=float))
    return np.concatenate(parts) if parts else np.zeros(0)


def interval(
    statistic: Statistic,
    n: int,
    *,
    resamples: int = RESAMPLES,
    level: float = LEVEL,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval of `statistic` over `n` samples.

    Statistics that recompute a whole metric suite, marked `slow`, use at most `SLOW_RESAMPLES`
    resamples. Statistics marked `centred` get the percentile interval shifted by the difference
    between the median of the resamples and the estimate on all samples, which is the spread of the
    resamples around that estimate. Resamples with a non finite value are ignored.

    Args:
        statistic: Statistic to resample.
        n: Number of test samples.
        resamples: Number of resamples drawn with replacement.
        level: Coverage of the interval in `(0, 1)`.
        seed: Seed of the resampling.

    Returns:
        Lower and upper bounds of the interval, both NaN when there are no samples or no resample
        has a finite value.
    """
    if getattr(statistic, "slow", False):
        resamples = min(resamples, SLOW_RESAMPLES)
    if n == 0:
        return float("nan"), float("nan")
    values = draws(statistic, n, resamples=resamples, seed=seed)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    if getattr(statistic, "centred", False):
        shift = float(np.median(values)) - statistic(np.arange(n))
        low, high = low - shift, high - shift
    return float(low), float(high)


def detection_statistic(
    metric: str,
    predictions: Sequence[NDArray[np.float64]],
    targets: Sequence[Target],
    n_classes: int,
) -> Statistic:
    """Resampled detection `metric`, with the detections of every image matched and ranked once.

    Matching depends on one image only, and the detections of each class are ranked by score once
    over all images. A resample then weights every detection by the number of times its image was
    drawn, which gives the curves of `summarize` on the pooled resampled images without pooling
    or sorting them again. Only the overlap thresholds that `metric` reads are computed. Detections
    of different images with exactly equal scores keep the order of their images instead of the
    order of the draw.

    Args:
        metric: Detection metric, one of `DETECTION`.
        predictions: One table of rows class, score, x0, y0, x1, y1 per image.
        targets: One table of rows class, x0, y0, x1, y1 per image.
        n_classes: Number of classes, including the background.

    Returns:
        Statistic of `metric` over the resampled images, NaN when no target occurs in them.
    """
    matched = [
        match(p, np.asarray(t, dtype=np.float64).reshape(-1, 5), n_classes)
        for p, t in zip(predictions, targets, strict=True)
    ]
    return matched_statistic(metric, matched, n_classes)


def matched_statistic(metric: str, matched: Sequence[Matches], n_classes: int) -> Statistic:
    """Resampled detection `metric` from the matches of every image, as `detection_statistic`.

    Its `batch` reads every resample at the true positives alone, whose weighted counts of
    detections are matrix products, and gives the same values as the statistic.

    Args:
        metric: Detection metric, one of `DETECTION`.
        matched: Matching outcome of every image.
        n_classes: Number of classes, including the background.

    Returns:
        Statistic of `metric` over the resampled images, NaN when no target occurs in them.
    """
    columns = {"box_ap50": [0], "box_ap75": [5]}.get(metric, list(range(len(IOU_THRESHOLDS))))
    counts = np.array([m.targets for m in matched], dtype=np.float64).reshape(-1, n_classes)
    image = np.repeat(np.arange(len(matched)), [len(m.scores) for m in matched])
    classes = np.concatenate([m.classes for m in matched]) if matched else np.zeros(0, np.int64)
    scores = np.concatenate([m.scores for m in matched]) if matched else np.zeros(0)
    hits = (
        np.concatenate([m.hits for m in matched])[:, columns]
        if matched
        else np.zeros((0, len(columns)), dtype=bool)
    )
    ranked = {}
    for cls in range(1, n_classes):
        chosen = np.flatnonzero(classes == cls)
        order = chosen[np.argsort(-scores[chosen], kind="stable")]
        ranked[cls] = (image[order], hits[order])

    def statistic(index: NDArray[np.intp]) -> float:
        drawn = np.bincount(index, minlength=len(matched)).astype(np.float64)
        totals = drawn @ counts
        present = [cls for cls in range(1, n_classes) if totals[cls] > 0]
        if not present:
            return float("nan")
        values = np.zeros((len(present), len(columns), 2))
        for row, cls in enumerate(present):
            images, outcomes = ranked[cls]
            weights = drawn[images]
            kept = weights > 0
            for column in range(len(columns)):
                values[row, column] = curve(outcomes[kept, column], totals[cls], weights[kept])
        return float(values[..., 1 if metric == "box_ar100" else 0].mean())

    hits_at: dict[tuple[int, int], tuple[NDArray[np.intp], NDArray[np.float64]]] = {}

    def batch(index: NDArray[np.intp]) -> NDArray[np.float64]:
        if not hits_at:
            for cls, (images, outcomes) in ranked.items():
                for column in range(len(columns)):
                    hits_at[cls, column] = _hit_counts(images, outcomes[:, column], len(matched))
        rows = len(index)
        offsets = index + len(matched) * np.arange(rows)[:, None]
        flat = np.bincount(offsets.ravel(), minlength=rows * len(matched)).astype(np.float64)
        drawn = flat.reshape(rows, len(matched))
        totals = drawn @ counts
        curves = {
            key: (np.cumsum(drawn[:, images], axis=1), drawn @ before.T)
            for key, (images, before) in hits_at.items()
        }
        result = np.full(rows, np.nan)
        for row in range(rows):
            present = [cls for cls in range(1, n_classes) if totals[row, cls] > 0]
            if not present:
                continue
            values = np.zeros((len(present), len(columns), 2))
            for place, cls in enumerate(present):
                for column in range(len(columns)):
                    true, seen = curves[cls, column]
                    values[place, column] = _hit_curve(true[row], seen[row], totals[row, cls])
            result[row] = float(values[..., 1 if metric == "box_ar100" else 0].mean())
        return result

    vars(statistic)["batch"] = batch
    return statistic


def _hit_counts(
    images: NDArray[np.intp], hits: NDArray[np.bool_], n_images: int
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Image of every true positive and the detections of each image ranked up to it.

    Args:
        images: Image of every ranked detection of one class.
        hits: Whether each ranked detection is a true positive at one overlap threshold.
        n_images: Number of images.

    Returns:
        The image of each true positive in rank order, of shape `(H,)`, and the number of
        detections of every image ranked at or above each true positive, of shape
        `(H, n_images)`.
    """
    positions = np.flatnonzero(hits)
    segment = np.searchsorted(positions, np.arange(len(images)), side="left")
    inside = segment < len(positions)
    before = np.zeros((len(positions), n_images))
    np.add.at(before, (segment[inside], images[inside]), 1.0)
    return images[positions], np.cumsum(before, axis=0)


def _hit_curve(
    true: NDArray[np.float64], seen: NDArray[np.float64], n_targets: float
) -> NDArray[np.float64]:
    """Values of `curve` on a resample, from the weighted counts at the true positives alone.

    Precision rises and recall grows only at true positives, so the precision envelope sampled
    at the recall levels and the maximal recall are read there. The weights are counts of draws,
    so the cumulative counts are whole numbers, exact in any order of summation, and every value
    equals that of `curve` on all the detections of the resample.

    Args:
        true: Weighted number of true positives up to each true positive, of shape `(H,)`.
        seen: Weighted number of detections up to each true positive, of shape `(H,)`.
        n_targets: Weighted number of targets of the class, positive.

    Returns:
        Average precision and maximal recall, both zero without a drawn detection.
    """
    if not len(true) or seen[-1] == 0:
        return np.zeros(2)
    with np.errstate(invalid="ignore"):
        precision = np.where(seen > 0, true / np.where(seen > 0, seen, 1), 0.0)
    recall = true / n_targets
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    index = np.searchsorted(recall, RECALL_LEVELS, side="left")
    sampled = np.where(index < len(envelope), envelope[np.minimum(index, len(envelope) - 1)], 0)
    return np.array([sampled.mean(), recall[-1]])


def averaged(statistics: Sequence[Statistic]) -> Statistic:
    """Mean of several statistics on the same resample, such as one per seed.

    A resample on which any of them is undefined is undefined. The combined statistic is marked
    `slow` or `centred` when any of the statistics is.

    Args:
        statistics: Statistics over the same samples.

    Returns:
        Statistic of the mean of their values.
    """

    def statistic(index: NDArray[np.intp]) -> float:
        return float(np.mean([each(index) for each in statistics]))

    for marker in ("slow", "centred"):
        setattr(statistic, marker, any(getattr(each, marker, False) for each in statistics))
    batches = [getattr(each, "batch", None) for each in statistics]
    if statistics and all(batch is not None for batch in batches):

        def batch(index: NDArray[np.intp]) -> NDArray[np.float64]:
            return np.mean(np.stack([each(index) for each in batches if each is not None]), axis=0)

        vars(statistic)["batch"] = batch
    return statistic


def mean_statistic(values: NDArray[np.float64]) -> Statistic:
    """Mean of per sample values, ignoring undefined ones.

    Args:
        values: Value of the metric on every sample, NaN where it is undefined.

    Returns:
        Statistic of the mean over the finite values of a resample, NaN when it has none.
    """

    def statistic(index: NDArray[np.intp]) -> float:
        chosen = values[index]
        return float(np.nanmean(chosen)) if np.isfinite(chosen).any() else float("nan")

    def batch(index: NDArray[np.intp]) -> NDArray[np.float64]:
        chosen = values[index]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            means = np.nanmean(chosen, axis=1)
        means[~np.isfinite(chosen).any(axis=1)] = np.nan
        return means

    vars(statistic)["batch"] = batch
    return statistic


def _single(
    metric: str, labels: NDArray[np.int64], probabilities: NDArray[np.float64]
) -> Callable[[NDArray[np.intp]], float] | None:
    """Fast resampled version of common single label metrics, or None for the others.

    It avoids recomputing the whole suite of `single_label` and agrees with it exactly, because
    it first normalises the probabilities of every sample to sum to one as `single_label` does.
    Probabilities in single precision, such as the votes of the k nearest neighbours, sum to one
    only up to rounding, and leaving them unnormalised would change their ties and with them
    the AUROC.

    Args:
        metric: Name of the metric.
        labels: Class indices of shape `(N,)`.
        probabilities: Class probabilities of shape `(N, C)`.

    Returns:
        Statistic of `metric`, or None when no fast version exists.
    """
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    predictions = probabilities.argmax(axis=1)
    n_classes = probabilities.shape[1]

    def auroc(index: NDArray[np.intp]) -> float:
        targets = labels[index]
        if len(np.unique(targets)) < n_classes:
            return float("nan")
        if n_classes == 2:
            return float(roc_auc_score(targets, probabilities[index, 1]))
        return float(roc_auc_score(targets, probabilities[index], multi_class="ovr"))

    simple: dict[str, Callable[[NDArray[np.int64], NDArray[np.int64]], float]] = {
        "accuracy": lambda t, p: float(accuracy_score(t, p)),
        "balanced_accuracy": lambda t, p: float(balanced_accuracy_score(t, p)),
        "mcc": lambda t, p: float(matthews_corrcoef(t, p)),
        "macro_f1": lambda t, p: float(
            f1_score(t, p, labels=np.arange(n_classes), average="macro", zero_division=0)
        ),
        "quadratic_kappa": lambda t, p: float(
            cohen_kappa_score(t, p, labels=np.arange(n_classes), weights="quadratic")
        ),
    }
    if metric == "auroc":
        if n_classes == 2:
            scores = probabilities[:, 1]
            vars(auroc)["batch"] = lambda index: _auroc_batch(labels[index], scores[index])
        else:
            ranking = _Ranking(labels, probabilities)
            vars(auroc)["batch"] = ranking.auroc
        return auroc
    if metric in simple:
        function = simple[metric]

        def statistic(index: NDArray[np.intp]) -> float:
            return function(labels[index], predictions[index])

        batched = _BATCHED.get(metric)
        if batched is not None:
            vars(statistic)["batch"] = lambda index: batched(
                _confusions(labels[index], predictions[index], n_classes)
            )
        return statistic
    counted = _COUNTED.get(metric)
    if counted is not None and (n_classes == 2 or metric not in _BINARY):
        return _batched(
            lambda index: counted(_confusions(labels[index], predictions[index], n_classes))
        )
    averaged = _per_sample(metric, labels, probabilities, predictions)
    if averaged is not None:
        return _batched(lambda index: averaged[index].mean(axis=-1))
    if metric == "ece":
        return _batched(lambda index: _ece_batch(labels[index], probabilities[index]))
    if metric == "auprc":
        indicators = np.eye(n_classes)[labels]

        def auprc(index: NDArray[np.intp]) -> float:
            present = np.unique(labels[index])
            return float(
                average_precision_score(
                    indicators[index][:, present], probabilities[index][:, present], average="macro"
                )
            )

        vars(auprc)["batch"] = _Ranking(labels, probabilities).auprc
        return auprc
    if metric == "spearman":

        def spearman(index: NDArray[np.intp]) -> float:
            targets = labels[index]
            if len(np.unique(targets)) < 2:
                return float("nan")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConstantInputWarning)
                return float(spearmanr(targets, predictions[index]).statistic)

        return spearman
    return None


def _batched(batch: Callable[[NDArray[np.intp]], NDArray[np.float64]]) -> Statistic:
    """Statistic of one resample from a function of a block of resamples, which it also carries."""

    def statistic(index: NDArray[np.intp]) -> float:
        return float(batch(index[None, :])[0])

    vars(statistic)["batch"] = batch
    return statistic


def _per_sample(
    metric: str,
    labels: NDArray[np.int64],
    probabilities: NDArray[np.float64],
    predictions: NDArray[np.int64],
) -> NDArray[np.float64] | None:
    """Value of every sample of a metric that is a mean over samples, or None for the others.

    The log loss clips probabilities to `[eps, 1 - eps]` as `log_loss` does, and the top k
    accuracy ranks the classes of a sample with the stable sort of `top_k_accuracy_score`.
    """
    rows = np.arange(len(labels))
    if metric == "log_loss":
        eps = np.finfo(probabilities.dtype).eps
        return -np.log(np.clip(probabilities[rows, labels], eps, 1 - eps))
    if metric == "brier":
        indicators = np.eye(probabilities.shape[1])[labels]
        return np.asarray(np.sum((probabilities - indicators) ** 2, axis=1), dtype=np.float64)
    if metric.startswith("top") and metric.endswith("_accuracy"):
        k = int(metric.removeprefix("top").removesuffix("_accuracy"))
        ranked = np.argsort(probabilities, axis=1, kind="mergesort")[:, ::-1][:, :k]
        return np.asarray((ranked == labels[:, None]).any(axis=1), dtype=np.float64)
    if metric == "mae":
        return np.abs(predictions - labels).astype(np.float64)
    if metric == "within_one_accuracy":
        return (np.abs(predictions - labels) <= 1).astype(np.float64)
    return None


def _ece_batch(
    targets: NDArray[np.int64], probabilities: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Expected calibration error of every resample, as `expected_calibration_error` bins it.

    Args:
        targets: Class indices of shape `(B, n)`, one resample per row.
        probabilities: Class probabilities of shape `(B, n, C)`.

    Returns:
        The error of every resample.
    """
    rows, n = targets.shape
    confidence = probabilities.max(axis=2)
    correct = (probabilities.argmax(axis=2) == targets).astype(np.float64)
    edges = np.linspace(0, 1, ECE_BINS + 1)
    bins = np.clip(np.digitize(confidence, edges[1:-1]), 0, ECE_BINS - 1)
    cells = (np.arange(rows)[:, None] * ECE_BINS + bins).ravel()
    size = rows * ECE_BINS

    def total(weights: NDArray[np.float64] | None) -> NDArray[np.float64]:
        counts = np.bincount(cells, weights=weights, minlength=size)
        return counts.reshape(rows, ECE_BINS).astype(np.float64)

    count = total(None)
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = np.abs(total(correct.ravel()) / count - total(confidence.ravel()) / count)
    return np.where(count > 0, count / n * gap, 0.0).sum(axis=1)


def _confusions(
    targets: NDArray[np.int64], predictions: NDArray[np.int64], n_classes: int
) -> NDArray[np.float64]:
    """Confusion matrix of every resample, targets along rows and predictions along columns.

    Args:
        targets: Class indices of shape `(B, n)`, one resample per row.
        predictions: Predicted class indices of the same shape.
        n_classes: Number of classes `C`.

    Returns:
        Counts of shape `(B, C, C)` as floats, exactly representable.
    """
    rows = len(targets)
    cells = (np.arange(rows)[:, None] * n_classes + targets) * n_classes + predictions
    counts = np.bincount(cells.ravel(), minlength=rows * n_classes * n_classes)
    return counts.reshape(rows, n_classes, n_classes).astype(np.float64)


def _mcc_batch(confusion: NDArray[np.float64]) -> NDArray[np.float64]:
    """Matthews correlation of every confusion matrix, as `matthews_corrcoef` computes it.

    Every intermediate value is a sum of products of counts, exact in double precision, so the
    results equal those of scikit-learn. A zero denominator gives zero, as there.

    Args:
        confusion: Counts of shape `(B, C, C)`.

    Returns:
        The coefficient of every resample.
    """
    t_sum = confusion.sum(axis=2)
    p_sum = confusion.sum(axis=1)
    n_correct = np.einsum("bii->b", confusion)
    n_samples = p_sum.sum(axis=1)
    cov_ytyp = n_correct * n_samples - (t_sum * p_sum).sum(axis=1)
    cov_ypyp = n_samples**2 - (p_sum * p_sum).sum(axis=1)
    cov_ytyt = n_samples**2 - (t_sum * t_sum).sum(axis=1)
    product = cov_ypyp * cov_ytyt
    with np.errstate(divide="ignore", invalid="ignore"):
        values = cov_ytyp / np.sqrt(product)
    return np.where(product == 0, 0.0, values)


def _quadratic_kappa_batch(confusion: NDArray[np.float64]) -> NDArray[np.float64]:
    """Quadratically weighted kappa of every confusion matrix, as `cohen_kappa_score` computes it.

    Undefined values, without samples or with a single label in common, are NaN as there.

    Args:
        confusion: Counts of shape `(B, C, C)`.

    Returns:
        The kappa of every resample.
    """
    n_classes = confusion.shape[1]
    sum0 = confusion.sum(axis=1)
    sum1 = confusion.sum(axis=2)
    total = sum0.sum(axis=1)
    grid = np.arange(n_classes, dtype=np.float64)
    weights = (grid[None, :] - grid[:, None]) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = np.einsum("bi,bj->bij", sum0, sum1) / total[:, None, None]
        numerator = (weights * confusion).reshape(len(confusion), -1).sum(axis=1)
        denominator = (weights * expected).reshape(len(confusion), -1).sum(axis=1)
        values = 1 - numerator / denominator
    return np.where((total == 0) | (denominator == 0), np.nan, values)


def _accuracy_batch(confusion: NDArray[np.float64]) -> NDArray[np.float64]:
    """Accuracy of every confusion matrix.

    Args:
        confusion: Counts of shape `(B, C, C)`.

    Returns:
        The share of correct predictions of every resample.
    """
    correct: NDArray[np.float64] = np.einsum("bii->b", confusion)
    return correct / confusion.sum(axis=(1, 2))


_BATCHED: dict[str, Callable[[NDArray[np.float64]], NDArray[np.float64]]] = {
    "mcc": _mcc_batch,
    "quadratic_kappa": _quadratic_kappa_batch,
    "accuracy": _accuracy_batch,
}
"""Single label metrics with a batched version, as functions of the confusion matrices."""


def _kappa_batch(
    confusion: NDArray[np.float64], weights: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Weighted kappa of every confusion matrix, as `cohen_kappa_score` computes it."""
    sum0 = confusion.sum(axis=1)
    sum1 = confusion.sum(axis=2)
    total = sum0.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = np.einsum("bi,bj->bij", sum0, sum1) / total[:, None, None]
        numerator = (weights * confusion).reshape(len(confusion), -1).sum(axis=1)
        denominator = (weights * expected).reshape(len(confusion), -1).sum(axis=1)
        values = 1 - numerator / denominator
    return np.where((total == 0) | (denominator == 0), np.nan, values)


def _kappa(power: int | None) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    """Batched kappa, unweighted for `None` and weighted by the distance to `power` otherwise."""

    def batch(confusion: NDArray[np.float64]) -> NDArray[np.float64]:
        grid = np.arange(confusion.shape[1], dtype=np.float64)
        if power is None:
            weights = 1.0 - np.eye(len(grid))
        else:
            weights = np.abs(grid[None, :] - grid[:, None]) ** power
        return _kappa_batch(confusion, weights)

    return batch


def _class_scores(
    confusion: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Precision, recall and F1 of every class with zero for an undefined one, and the support."""
    tp = np.einsum("bii->bi", confusion)
    predicted = confusion.sum(axis=1)
    support = confusion.sum(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        recall = np.where(support > 0, tp / support, 0.0)
        denominator = 2 * tp + (predicted - tp) + (support - tp)
        f1 = np.where(denominator > 0, 2 * tp / denominator, 0.0)
    return precision, recall, f1, support


def _balanced_accuracy_batch(confusion: NDArray[np.float64]) -> NDArray[np.float64]:
    """Mean recall over the classes present among the targets of every resample."""
    _, recall, _, support = _class_scores(confusion)
    present = support > 0
    return np.where(present, recall, 0.0).sum(axis=1) / present.sum(axis=1)


def _weighted_f1_batch(confusion: NDArray[np.float64]) -> NDArray[np.float64]:
    """F1 of every class averaged with the weights of the class supports."""
    _, _, f1, support = _class_scores(confusion)
    total = support.sum(axis=1)
    return np.where(total > 0, (f1 * support).sum(axis=1) / np.maximum(total, 1), 0.0)


def _binary_ratio(
    numerator: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    denominator: Callable[[NDArray[np.float64]], NDArray[np.float64]],
) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    """Batched ratio of counts of a binary confusion matrix, NaN when the denominator is zero."""

    def batch(confusion: NDArray[np.float64]) -> NDArray[np.float64]:
        top, bottom = numerator(confusion), denominator(confusion)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(bottom > 0, top / bottom, np.nan)

    return batch


def _tp(c: NDArray[np.float64]) -> NDArray[np.float64]:
    return c[:, 1, 1]


def _tn(c: NDArray[np.float64]) -> NDArray[np.float64]:
    return c[:, 0, 0]


def _fp(c: NDArray[np.float64]) -> NDArray[np.float64]:
    return c[:, 0, 1]


def _fn(c: NDArray[np.float64]) -> NDArray[np.float64]:
    return c[:, 1, 0]


_BINARY = ("sensitivity", "specificity", "ppv", "npv", "f1")
"""Metrics of class 1 as the positive class, defined for binary tasks only."""

_COUNTED: dict[str, Callable[[NDArray[np.float64]], NDArray[np.float64]]] = {
    "balanced_accuracy": _balanced_accuracy_batch,
    "macro_f1": lambda c: _class_scores(c)[2].mean(axis=1),
    "weighted_f1": _weighted_f1_batch,
    "macro_precision": lambda c: _class_scores(c)[0].mean(axis=1),
    "macro_recall": lambda c: _class_scores(c)[1].mean(axis=1),
    "cohen_kappa": _kappa(None),
    "linear_kappa": _kappa(1),
    "sensitivity": _binary_ratio(_tp, lambda c: _tp(c) + _fn(c)),
    "specificity": _binary_ratio(_tn, lambda c: _tn(c) + _fp(c)),
    "ppv": _binary_ratio(_tp, lambda c: _tp(c) + _fp(c)),
    "npv": _binary_ratio(_tn, lambda c: _tn(c) + _fn(c)),
    "f1": _binary_ratio(lambda c: 2 * _tp(c), lambda c: 2 * _tp(c) + _fp(c) + _fn(c)),
}
"""Single label metrics computed from the confusion matrices alone, beyond those of `simple`."""


class _Ranking:
    """One versus rest ranking metrics of every class on resamples, from a single sort per class.

    A resample drawn with replacement weighs every sample by the number of times it was drawn, so
    the scores of every class are sorted once and grouped by tied value, and the curves of a block
    of resamples follow from weighted sums over those groups. The one versus rest AUROC is the
    weighted Mann Whitney statistic with ties counted as one half, and the average precision sums
    the precision at every distinct score weighted by the gain in recall, as `roc_auc_score` and
    `average_precision_score` compute them up to floating point rounding.

    Args:
        labels: Class indices of shape `(N,)`.
        probabilities: Class probabilities of shape `(N, C)`.
    """

    def __init__(self, labels: NDArray[np.int64], probabilities: NDArray[np.float64]) -> None:
        self.n, self.n_classes = probabilities.shape
        self.orders = []
        self.starts = []
        self.positive = []
        for c in range(self.n_classes):
            order = np.argsort(-probabilities[:, c], kind="mergesort")
            ranked = probabilities[order, c]
            self.orders.append(order)
            self.starts.append(np.flatnonzero(np.r_[True, ranked[1:] != ranked[:-1]]))
            self.positive.append((labels[order] == c).astype(np.float64))

    def _groups(self, index: NDArray[np.intp], c: int) -> tuple[NDArray[np.float64], ...]:
        """Weights of the positive and negative samples of every tied group, by descending score."""
        rows = len(index)
        cells = (np.arange(rows)[:, None] * self.n + index).ravel()
        weights = np.bincount(cells, minlength=rows * self.n).reshape(rows, self.n)
        ordered = weights[:, self.orders[c]].astype(np.float64)
        positive = np.add.reduceat(ordered * self.positive[c], self.starts[c], axis=1)
        negative = np.add.reduceat(ordered, self.starts[c], axis=1) - positive
        return positive, negative

    def auroc(self, index: NDArray[np.intp]) -> NDArray[np.float64]:
        """Macro one versus rest AUROC of every resample, NaN unless every class occurs.

        Args:
            index: Resampled sample indices of shape `(B, n)`.

        Returns:
            The AUROC of every resample.
        """
        values = np.zeros(len(index))
        complete = np.ones(len(index), dtype=bool)
        for c in range(self.n_classes):
            positive, negative = self._groups(index, c)
            below = negative[:, ::-1].cumsum(axis=1)[:, ::-1] - negative
            pairs = positive.sum(axis=1) * negative.sum(axis=1)
            complete &= pairs > 0
            with np.errstate(divide="ignore", invalid="ignore"):
                values += (positive * (below + negative / 2)).sum(axis=1) / pairs
        return np.where(complete, values / self.n_classes, np.nan)

    def auprc(self, index: NDArray[np.intp]) -> NDArray[np.float64]:
        """Macro average precision over the classes that occur in every resample.

        Args:
            index: Resampled sample indices of shape `(B, n)`.

        Returns:
            The average precision of every resample.
        """
        total = np.zeros(len(index))
        present = np.zeros(len(index))
        for c in range(self.n_classes):
            positive, negative = self._groups(index, c)
            hits = positive.cumsum(axis=1)
            called = hits + negative.cumsum(axis=1)
            count = hits[:, -1]
            with np.errstate(divide="ignore", invalid="ignore"):
                precision = np.where(called > 0, hits / called, 0.0)
                score = (positive * precision).sum(axis=1) / count
            total += np.where(count > 0, score, 0.0)
            present += count > 0
        return total / present


def _auroc_batch(targets: NDArray[np.int64], scores: NDArray[np.float64]) -> NDArray[np.float64]:
    """Binary AUROC of every resample from the ranks of its scores.

    The area under the ROC curve equals the Mann Whitney statistic with tied scores counted as
    one half, so it agrees with `roc_auc_score` up to floating point rounding. A resample with a
    single class gives NaN, as the point statistic does.

    Args:
        targets: Class indices of shape `(B, n)` in `{0, 1}`.
        scores: Scores of the positive class of the same shape.

    Returns:
        The AUROC of every resample.
    """
    ranks = rankdata(scores, axis=1, method="average")
    positives = targets.sum(axis=1).astype(np.float64)
    negatives = targets.shape[1] - positives
    rank_sum = np.where(targets == 1, ranks, 0.0).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        values = (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)
    return np.where((positives == 0) | (negatives == 0), np.nan, values)


class _Contingency:
    """Agreement between clusters and classes on resamples, from their contingency tables.

    The table of every resample of a block comes from one weighted count, and the scores follow
    the computations of scikit-learn on the classes and clusters present in the resample. The
    adjusted Rand index and the cluster accuracy are sums of products of counts, exact in double
    precision, and the mutual informations agree up to floating point rounding.

    Args:
        labels: Class indices of shape `(N,)`.
        clusters: Cluster indices of shape `(N,)`.
    """

    def __init__(self, labels: NDArray[np.int64], clusters: NDArray[np.int64]) -> None:
        self.size = int(max(labels.max(initial=0), clusters.max(initial=0))) + 1
        self.cells = labels * self.size + clusters

    def tables(self, index: NDArray[np.intp]) -> NDArray[np.int64]:
        """Contingency table of every resample, classes along rows and clusters along columns."""
        rows, area = len(index), self.size * self.size
        cells = (np.arange(rows)[:, None] * area + self.cells[index]).ravel()
        counts = np.bincount(cells, minlength=rows * area)
        return counts.reshape(rows, self.size, self.size).astype(np.int64)

    def ari(self, index: NDArray[np.intp]) -> NDArray[np.float64]:
        """Adjusted Rand index of every resample, as `adjusted_rand_score` computes it."""
        table = self.tables(index)
        n = table.sum(axis=(1, 2))
        n_c, n_k = table.sum(axis=2), table.sum(axis=1)
        squares = (table**2).sum(axis=(1, 2))
        fp = np.einsum("bij,bj->b", table, n_k) - squares
        fn = np.einsum("bij,bi->b", table, n_c) - squares
        tp = squares - n
        tn = n**2 - fp - fn - squares
        with np.errstate(divide="ignore", invalid="ignore"):
            values = 2.0 * (tp * tn - fn * fp) / ((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn))
        return np.where((fn == 0) & (fp == 0), 1.0, values)

    def accuracy(self, index: NDArray[np.intp]) -> NDArray[np.float64]:
        """Share of samples whose cluster is matched to their class by the best one to one map."""
        values = []
        for table in self.tables(index):
            rows, cols = linear_sum_assignment(table.T, maximize=True)
            values.append(table.T[rows, cols].sum() / max(table.sum(), 1))
        return np.array(values, dtype=np.float64)

    def information(self, index: NDArray[np.intp], adjusted: bool) -> NDArray[np.float64]:
        """Normalized or adjusted mutual information of every resample, arithmetic mean."""
        values = []
        for table in self.tables(index):
            table = table[table.sum(axis=1) > 0][:, table.sum(axis=0) > 0]
            values.append(_information(table, adjusted))
        return np.array(values, dtype=np.float64)


def _information(table: NDArray[np.int64], adjusted: bool) -> float:
    """Mutual information score of one contingency table of present classes and clusters."""
    classes, clusters = table.shape
    if classes == clusters == 1 or classes == clusters == 0:
        return 1.0
    if adjusted and (classes == 1 or clusters == 1):
        return 0.0
    rows, cols = np.nonzero(table)
    values = table[rows, cols]
    total = int(table.sum())
    pi, pj = table.sum(axis=1), table.sum(axis=0)
    if len(pi) == 1 or len(pj) == 1:
        mi = 0.0
    else:
        share = values / total
        outer = pi.take(rows).astype(np.int64) * pj.take(cols).astype(np.int64)
        log_outer = -np.log(outer) + math.log(pi.sum()) + math.log(pj.sum())
        terms = share * (np.log(values) - math.log(total)) + share * log_outer
        terms = np.where(np.abs(terms) < np.finfo(terms.dtype).eps, 0.0, terms)
        mi = float(np.clip(terms.sum(), 0.0, None))
    if not adjusted and mi == 0:
        return 0.0
    normalizer = (_entropy(pi) + _entropy(pj)) / 2
    if not adjusted:
        return float(mi / normalizer)
    emi = expected_mutual_information(table, total)
    eps = np.finfo("float64").eps
    denominator = normalizer - emi
    denominator = min(denominator, -eps) if denominator < 0 else max(denominator, eps)
    numerator = mi - emi
    numerator = min(numerator, -eps) if numerator < 0 else max(numerator, eps)
    return float(numerator / denominator)


def _entropy(counts: NDArray[np.int64]) -> float:
    """Entropy of a labelling from the counts of its labels, as scikit-learn computes it."""
    if len(counts) == 0:
        return 1.0
    counts = counts.astype(np.float64)
    total = counts.sum()
    return float(-np.sum((counts / total) * (np.log(counts) - math.log(total))))


def clustering_statistic(
    metric: str, labels: NDArray[np.int64], clusters: NDArray[np.int64]
) -> Statistic:
    """Resampled agreement `metric` between clusters and classes, as `clustering` names them.

    Args:
        metric: One of `nmi`, `ami`, `ari` and `cluster_accuracy`.
        labels: Class indices of shape `(N,)`.
        clusters: Cluster indices of shape `(N,)`.

    Returns:
        Statistic of `metric` over the resampled samples, with its batched version.
    """
    contingency = _Contingency(labels, clusters)
    batches: dict[str, Callable[[NDArray[np.intp]], NDArray[np.float64]]] = {
        "nmi": lambda index: contingency.information(index, adjusted=False),
        "ami": lambda index: contingency.information(index, adjusted=True),
        "ari": contingency.ari,
        "cluster_accuracy": contingency.accuracy,
    }
    return _batched(batches[metric])


def prediction_statistic(
    kind: TaskKind,
    metric: str,
    probabilities: NDArray[np.float64],
    targets: tuple[Target, ...],
    n_classes: int,
) -> Statistic:
    """Resampled `metric` of class probabilities against their targets.

    Common single label metrics and multilabel ranking metrics have fast versions, and any other
    metric recomputes `score` on every resample and is marked `slow`.

    Args:
        kind: Kind of the image level task.
        metric: Name of the metric.
        probabilities: Class or label probabilities of shape `(N, C)`.
        targets: Class indices or indicator vectors of the samples.
        n_classes: Number of classes.

    Returns:
        Statistic of `metric` over the resampled samples.
    """
    if kind in (TaskKind.CLASSIFICATION, TaskKind.ORDINAL):
        labels = np.asarray(targets, dtype=np.int64)
        fast = _single(metric, labels, probabilities)
        if fast is not None:
            return fast
    if kind is TaskKind.MULTILABEL and metric in _MULTILABEL:
        indicators = np.stack([np.asarray(t) for t in targets])
        return _multilabel(metric, indicators, probabilities)

    def statistic(index: NDArray[np.intp]) -> float:
        chosen = tuple(targets[i] for i in index)
        return score(kind, probabilities[index], chosen, n_classes, [metric])[metric]

    vars(statistic)["slow"] = True
    return statistic


_MULTILABEL: dict[str, Callable[[NDArray[np.int64], NDArray[np.float64]], float]] = {
    "macro_ap": macro_ap,
    "micro_ap": micro_ap,
    "macro_auroc": macro_auroc,
    "lrap": lrap,
}
"""Multilabel ranking metrics with a fast resampled version, as functions of targets and scores."""


def _multilabel(
    metric: str, indicators: NDArray[np.int64], probabilities: NDArray[np.float64]
) -> Statistic:
    """Fast resampled multilabel ranking metric, under the conventions of `multilabel`.

    Label wise averages leave out the labels that are constant on the resample, and label
    ranking average precision leaves out its examples without a positive label, exactly as the
    point estimate does on the test set. Micro averages pool every label decision.

    Args:
        metric: Name of the metric, a key of `_MULTILABEL`.
        indicators: Label indicators of shape `(N, C)`.
        probabilities: Label probabilities of shape `(N, C)`.

    Returns:
        Statistic of `metric`, NaN on resamples where a label wise average has no label that
            varies or label ranking average precision has no example with a positive label.
    """
    function = _MULTILABEL[metric]

    def statistic(index: NDArray[np.intp]) -> float:
        chosen = indicators[index]
        if metric in ("macro_ap", "macro_auroc") and not varying_labels(chosen).any():
            return float("nan")
        if metric == "lrap" and not ranked_examples(chosen).any():
            return float("nan")
        return function(chosen, probabilities[index])

    return statistic
