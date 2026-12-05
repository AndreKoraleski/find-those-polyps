"""Evaluation of one or several encoders on every selected task and protocol.

Predictors are fitted on the training partition under each label budget, model selection uses the
validation partition, and every reported number, aggregated or per image, is measured on the
canonical test partition. Encoders evaluated together share one pass over the images of each task,
so that a streamed dataset is downloaded once for all of them.
"""

import os
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from datetime import UTC, datetime
from difflib import get_close_matches
from fnmatch import fnmatch
from itertools import batched
from math import nan
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt

from find_those_polyps.data.paths import default_data_root
from find_those_polyps.evaluation.features import Features, extract_many
from find_those_polyps.evaluation.leaderboard import Leaderboard, LeaderboardRow
from find_those_polyps.evaluation.protocols import PROTOCOLS, DirectProtocol, Protocol
from find_those_polyps.evaluation.protocols.base import Draw
from find_those_polyps.evaluation.records import (
    classification_records,
    detection_records,
    write_records,
)
from find_those_polyps.evaluation.store import FeatureStore
from find_those_polyps.logging import get_logger
from find_those_polyps.metrics import MASKED, Predictions, metric_names, score
from find_those_polyps.metrics.bootstrap import (
    Statistic,
    averaged,
    detection_statistic,
    mean_statistic,
    prediction_statistic,
)
from find_those_polyps.metrics.bootstrap import interval as bootstrap_interval
from find_those_polyps.metrics.detection import agnostic, agnostic_matches, match, summarize
from find_those_polyps.metrics.segmentation import per_image, per_image_runs
from find_those_polyps.models.encoder import Encoder
from find_those_polyps.pretraining.corpora import load_corpora
from find_those_polyps.registry.schema import Access, Registry
from find_those_polyps.registry.store import build_task, load_registry
from find_those_polyps.tasks.budgets import budget_indices
from find_those_polyps.tasks.loaders.base import FileLoader
from find_those_polyps.tasks.schema import FULL, Budget, Sample, Split, TaskKind, TaskSpec
from find_those_polyps.tasks.task import LazySamples, Task

log = get_logger(__name__)

SINGLE_LABEL = frozenset({TaskKind.CLASSIFICATION, TaskKind.ORDINAL})


def default_device() -> str:
    """Default torch device of an evaluation.

    Returns:
        `cuda` when a CUDA device is available, else `cpu`.
    """
    return "cuda" if torch.cuda.is_available() else "cpu"


def default_workers() -> int:
    """Default number of host workers of an evaluation.

    Returns:
        The number of processors, at most eight, and at least one.
    """
    return min(8, os.cpu_count() or 1)


class EvaluationError(RuntimeError):
    """Some tasks failed, while the results of the others were recorded on the leaderboard."""


class EvaluationConfig(BaseModel):
    """Task selection and execution settings of an evaluation.

    Tasks are selected by glob patterns over their identifiers. Datasets listed in `pretrained_on`
    are excluded together with every dataset documented to overlap them, which prevents scoring an
    encoder on images it has seen. The confidence interval of each score comes from resampling the
    test set, the statistic being the mean over seeds of the primary metric on the same resampled
    images.

    Attributes:
        tasks: Glob patterns over task identifiers selecting the tasks, all of them by default.
            A pattern matching no registered task is an error.
        exclude_tasks: Glob patterns of tasks to skip among the selected ones, none by default.
        exclude_datasets: Keys of registered datasets whose tasks are skipped, none by default.
        pretrained_on: Keys of datasets seen in pretraining besides those the encoder declares.
            Tasks on them and on every dataset documented to overlap them are skipped.
        protocols: Names of the protocols to run, every registered protocol by default.
        seeds: Repeats of every reduced budget and of stochastic protocols, 5 by default. Full
            budgets of deterministic protocols run once.
        batch_size: Number of images encoded together, 64 by default.
        device: Torch device of the encoder and the probes, `cuda` when available and `cpu`
            otherwise.
        data_root: Folder of the datasets, `FIND_THOSE_POLYPS_DATA` or `data` by default.
        leaderboard: CSV file of the leaderboard, `results/leaderboard.csv` by default.
        per_image_dir: Folder of the per image results, `results/per_image` by default and
            `None` to write none.
        stream: Whether datasets missing under `data_root` are streamed from their official
            host, true by default.
        cache: Whether streamed files are kept under `data_root`, true by default.
        download: Whether datasets missing under `data_root` are downloaded whole, one request
            per published file, before they are read, instead of streamed. False by default.
        feature_cache: Whether the features of every image are kept in a `.features` folder
            under `data_root`, keyed by the fingerprint of the encoder, so that later runs of
            the same encoder do not encode the images again. True by default.
        resume: Whether to skip the settings already on the leaderboard for the same model and
            the same task and protocol definitions, false by default.
        bootstrap: Number of test resamples of the confidence interval of each score, 1000 by
            default and zero to disable it.
        limit: Maximum number of samples kept in each partition for a quick smoke test, whose
            results go to a `smoke` folder beside the leaderboard and the per image results.
            `None`, the default, keeps every sample.
        workers: Host workers keeping the device busy, the number of processors up to eight by
            default. As many threads preprocess images ahead of the device and as many processes
            compute the per image segmentation metrics, and zero does both in the calling
            thread. Results do not depend on it.
        prefetch: Batches of each encoder prepared ahead of the one being encoded when `workers`
            is positive, 2 by default.
        models_together: Largest number of encoders that share the features of a task, which are
            extracted together and held in memory until each encoder has been scored, all of them
            by default. Smaller groups read the images of a task once per group but bound the
            memory taken by dense features, which grows with the number of encoders.
        preprocess_on_device: Whether encoders resize their images on `device` instead of the
            host, false by default. It applies to encoders whose `preprocess` honours
            `Encoder.preprocess_device`, the reference encoders and the default one among them.
            It is faster for large images, but the antialiasing of the accelerator differs
            slightly from that of the host, by about one part in a thousand of the features of a
            ResNet-50, so those features are cached apart.
    """

    model_config = ConfigDict(frozen=True)

    tasks: tuple[str, ...] = ("*",)
    exclude_tasks: tuple[str, ...] = ()
    exclude_datasets: tuple[str, ...] = ()
    pretrained_on: tuple[str, ...] = ()
    protocols: tuple[str, ...] = tuple(PROTOCOLS)
    seeds: PositiveInt = 5
    batch_size: PositiveInt = 64
    device: str = Field(default_factory=default_device)
    data_root: Path = Field(default_factory=default_data_root)
    leaderboard: Path = Path("results/leaderboard.csv")
    per_image_dir: Path | None = Path("results/per_image")
    stream: bool = True
    cache: bool = True
    download: bool = False
    feature_cache: bool = True
    resume: bool = False
    bootstrap: int = Field(default=1000, ge=0)
    limit: PositiveInt | None = None
    workers: NonNegativeInt = Field(default_factory=default_workers)
    prefetch: PositiveInt = 2
    models_together: PositiveInt | None = None
    preprocess_on_device: bool = False


def _unknown(kind: str, names: Iterable[str], known: Iterable[str]) -> ValueError:
    """Error naming unknown entries together with the closest known ones.

    Args:
        kind: Plural noun naming the entries in the message, for instance `protocols`.
        names: Unknown entries.
        known: Valid entries, all listed when there are at most twelve and none is close.

    Returns:
        The error, to be raised by the caller.
    """
    choices = sorted(known)
    parts = []
    for name in sorted(names):
        close = get_close_matches(name, choices, n=3, cutoff=0.4)
        if close:
            parts.append(f"{name!r} (did you mean {', '.join(close)})")
        elif len(choices) <= 12:
            parts.append(f"{name!r} (choose from {', '.join(choices)})")
        else:
            parts.append(repr(name))
    return ValueError(f"unknown {kind} {', '.join(parts)}")


def select_tasks(registry: Registry, config: EvaluationConfig) -> list[TaskSpec]:
    """Registered tasks admitted by the configuration.

    Unknown dataset keys and task patterns that match no registered task are errors, since they
    usually are typing mistakes that would silently change the evaluation. A pretraining dataset
    that neither is registered nor overlaps a registered one shares no image with any task, which
    is logged with the closest known keys in case of a typing mistake. Every skipped task is
    logged with the reason.

    Args:
        registry: Registry of datasets and tasks.
        config: Settings holding the task patterns and the excluded and pretraining datasets.

    Returns:
        The specifications of the selected tasks in registry order.

    Raises:
        ValueError: If an excluded dataset key is not registered or a task pattern matches no
            registered task.
    """
    known = {dataset.key for dataset in registry.datasets}
    unknown = set(config.exclude_datasets) - known
    if unknown:
        raise _unknown("dataset keys", unknown, known)
    corpora = registry.corpora() | {card.key for card in load_corpora()}
    for key in sorted(set(config.pretrained_on) - corpora):
        close = get_close_matches(key, sorted(corpora), n=3, cutoff=0.6)
        log.warning("pretraining dataset overlaps no task", dataset=key, closest=close)
    ids = [spec.id for spec in registry.tasks]
    unmatched = [p for p in config.tasks if not any(fnmatch(i, p) for i in ids)]
    if unmatched:
        raise _unknown("task patterns", unmatched, ids)
    contaminated = registry.overlapping(set(config.pretrained_on))
    selected = []
    for spec in registry.tasks:
        if not any(fnmatch(spec.id, pattern) for pattern in config.tasks):
            continue
        reason = None
        if any(fnmatch(spec.id, pattern) for pattern in config.exclude_tasks):
            reason = "task excluded"
        elif spec.dataset in config.exclude_datasets:
            reason = "dataset excluded"
        elif spec.dataset in contaminated:
            reason = "dataset overlaps pretraining data"
        if reason:
            log.info("skipping task", task=spec.id, reason=reason)
        else:
            selected.append(spec)
    return selected


def resolve_protocols(names: Sequence[str]) -> list[Protocol]:
    """Default protocol instances for the given names.

    Args:
        names: Names of registered protocols.

    Returns:
        The protocol instances in the order of `names`.

    Raises:
        ValueError: If a name is not a registered protocol.
    """
    unknown = set(names) - set(PROTOCOLS)
    if unknown:
        raise _unknown("protocols", unknown, PROTOCOLS)
    return [PROTOCOLS[name] for name in names]


def score_run(
    spec: TaskSpec, predictions: Predictions, test: Features, workers: int = 0
) -> tuple[dict[str, float], pd.DataFrame]:
    """Aggregated test metrics and the per image records of one run.

    Segmentation metrics are means of per image values, detection metrics are computed over the
    matches of every image, and the other kinds are scored on the probability matrix.

    Args:
        spec: Task the predictions were made for.
        predictions: Class probabilities of shape (N, C), an iterable of (C, H, W) probability
            maps or one table of scored boxes of shape (M, 6) per image, depending on the task
            kind.
        test: Test features whose targets, identifiers and paths are used.
        workers: Processes computing the per image segmentation metrics, none by default.

    Returns:
        The value of every metric and one record per test image, starting with its identifier
        and path.

    Raises:
        TypeError: If the type of `predictions` does not match the task kind.
    """
    n_classes = len(spec.classes)
    if spec.kind in MASKED:
        if isinstance(predictions, np.ndarray):
            raise TypeError("segmentation expects an iterable of probability maps")
        masks = [np.asarray(t) for t in test.targets]
        maps = cast(Iterable[NDArray[np.float32]], predictions)
        multilabel = spec.kind is TaskKind.MULTILABEL_SEGMENTATION
        records = pd.DataFrame(
            per_image(maps, masks, n_classes, multilabel=multilabel, workers=workers)
        )
        names = metric_names(spec.kind, n_classes)
        metrics = {name: float(records[name].mean()) for name in names if name in records}
    elif spec.kind is TaskKind.DETECTION:
        if isinstance(predictions, np.ndarray):
            raise TypeError("detection expects one table of scored boxes per image")
        boxes = [np.asarray(t, dtype=np.float64).reshape(-1, 5) for t in test.targets]
        tables = list(predictions)
        matched = [match(p, t, n_classes) for p, t in zip(tables, boxes, strict=True)]
        metrics = summarize(matched, n_classes)
        merged = agnostic_matches(tables, boxes) if n_classes > 2 else None
        if merged is not None:
            metrics |= agnostic(merged)
        records = detection_records(matched, boxes, merged)
    else:
        if not isinstance(predictions, np.ndarray):
            raise TypeError(f"{spec.kind} expects a probability matrix")
        metrics = score(spec.kind, predictions, test.targets, n_classes)
        records = classification_records(spec, predictions, test.targets)
    records.insert(0, "sample_id", list(test.ids) or range(len(records)))
    records.insert(1, "path", list(test.paths) or "")
    return metrics, records


def score_masked_runs(
    spec: TaskSpec, runs: Sequence[Predictions], test: Features, workers: int = 0
) -> list[tuple[dict[str, float], pd.DataFrame]]:
    """Scores of several segmentation runs on the same test images, each as `score_run` gives it.

    The maps of all runs are scored together, one image at a time, so that the work on each
    target is shared by the runs.

    Args:
        spec: Segmentation task the predictions were made for.
        runs: Iterable of (C, H, W) probability maps of every run, one per test image each.
        test: Test features whose targets, identifiers and paths are used.
        workers: Processes computing the per image metrics, none by default.

    Returns:
        The value of every metric and one record per test image of every run, in the order of
        `runs`.

    Raises:
        TypeError: If a run is a probability matrix instead of maps.
    """
    if any(isinstance(run, np.ndarray) for run in runs):
        raise TypeError("segmentation expects an iterable of probability maps")
    n_classes = len(spec.classes)
    masks = [np.asarray(t) for t in test.targets]
    multilabel = spec.kind is TaskKind.MULTILABEL_SEGMENTATION
    maps = [cast(Iterable[NDArray[np.float32]], run) for run in runs]
    names = metric_names(spec.kind, n_classes)
    scored = []
    for records in per_image_runs(maps, masks, n_classes, multilabel=multilabel, workers=workers):
        frame = pd.DataFrame(records)
        metrics = {name: float(frame[name].mean()) for name in names if name in frame}
        frame.insert(0, "sample_id", list(test.ids) or range(len(frame)))
        frame.insert(1, "path", list(test.paths) or "")
        scored.append((metrics, frame))
    return scored


def budget_validation(val: Features, budget: Budget, spec: TaskSpec, seed: int) -> Features:
    """Validation subset matching a reduced label budget, so that selection uses no more labels.

    The budget rule is applied to the validation partition, for instance five shots per class at
    `shots:5`, which keeps the total of labels proportional to the budget. The full partition is
    kept under the full budget and when the budget covers it.

    Args:
        val: Validation features.
        budget: Label budget of the run.
        spec: Task, whose kind decides whether the draw is stratified by class.
        seed: Seed of the draw, the seed of the run.

    Returns:
        The validation features restricted to the drawn samples.
    """
    indices = validation_indices(val, budget, spec, seed)
    return val if indices is None else val.subset(indices)


def validation_indices(
    val: Features, budget: Budget, spec: TaskSpec, seed: int
) -> NDArray[np.intp] | None:
    """Positions of the validation subset that `budget_validation` keeps.

    Args:
        val: Validation features.
        budget: Label budget of the run.
        spec: Task, whose kind decides whether the draw is stratified by class.
        seed: Seed of the draw, the seed of the run.

    Returns:
        Positions into the validation partition, or None when the whole partition is kept.
    """
    n_val = len(val.targets)
    if budget.is_full or budget.size(n_val, len(spec.classes)) >= n_val:
        return None
    labels = val.labels() if spec.kind in SINGLE_LABEL else None
    return budget_indices(budget, n_val, labels, seed)


def _repeats(
    protocol: Protocol,
    train: Features,
    val: Features,
    test: Features,
    spec: TaskSpec,
    draws: Sequence[Draw],
    *,
    device: torch.device,
    workers: int,
) -> Iterator[tuple[int, dict[str, float], pd.DataFrame, Statistic]]:
    """Metrics, per image records and primary statistic of every repeat of a protocol, lazily.

    Direct protocols measure each repeat in turn. Other protocols fit their repeats through
    `predict_runs`, which may fit all of them before the first is scored, and the repeats of a
    segmentation task are scored together, sharing the work on each target.

    Args:
        protocol: Protocol to run.
        train: Whole training partition.
        val: Whole validation partition.
        test: Test partition.
        spec: Task specification.
        draws: Seed and samples of every repeat.
        device: Device of the computation.
        workers: Worker processes of the per image segmentation metrics.

    Yields:
        The seed, the test metrics, the per image records and the primary statistic of every
        repeat in the order of `draws`.
    """
    if isinstance(protocol, DirectProtocol):
        for draw in draws:
            subset, held_out = draw.partitions(train, val)
            metrics, records = protocol.measure(
                subset, held_out, test, spec, seed=draw.seed, device=device
            )
            statistic = protocol.statistic(records)
            records.insert(0, "sample_id", list(test.ids) or range(len(records)))
            records.insert(1, "path", list(test.paths) or "")
            yield draw.seed, metrics, records, statistic
        return
    predictions = protocol.predict_runs(train, val, test, spec, draws, device=device)
    if spec.kind in MASKED:
        runs = list(predictions)
        scored = score_masked_runs(spec, runs, test, workers=workers)
        for draw, run, (metrics, records) in zip(draws, runs, scored, strict=True):
            yield draw.seed, metrics, records, primary_statistic(spec, run, records, test)
        return
    for draw, prediction in zip(draws, predictions, strict=True):
        metrics, records = score_run(spec, prediction, test, workers=workers)
        yield draw.seed, metrics, records, primary_statistic(spec, prediction, records, test)


def primary_statistic(
    spec: TaskSpec, predictions: Predictions, records: pd.DataFrame, test: Features
) -> Statistic:
    """Primary metric of the task on resampled test samples.

    Args:
        spec: Task whose primary metric is measured.
        predictions: Predictions of the run on the test partition.
        records: Per image records of the run, whose primary metric column is averaged for
            segmentation tasks.
        test: Test features with the targets.

    Returns:
        A statistic mapping resampled test indices to the primary metric.
    """
    if spec.kind in MASKED:
        return mean_statistic(records[spec.primary_metric].to_numpy(dtype=float))
    if spec.kind is TaskKind.DETECTION:
        tables = cast(Sequence[NDArray[np.float64]], predictions)
        return detection_statistic(spec.primary_metric, tables, test.targets, len(spec.classes))
    assert isinstance(predictions, np.ndarray)
    return prediction_statistic(
        spec.kind, spec.primary_metric, predictions, test.targets, len(spec.classes)
    )


def declaration(encoder: Encoder, config: EvaluationConfig) -> tuple[str, ...] | None:
    """Pretraining datasets declared by the encoder and the configuration.

    Args:
        encoder: Encoder whose card may declare pretraining datasets.
        config: Settings listing further pretraining datasets.

    Returns:
        The sorted union of both declarations, or `None` when the encoder declared nothing and
        the configuration lists no dataset.

    Raises:
        pydantic.ValidationError: If the metadata of the encoder is malformed.
    """
    declared = encoder.card.pretrained_on
    if declared is None and not config.pretrained_on:
        return None
    return tuple(sorted(set(declared or ()) | set(config.pretrained_on)))


def describe(declared: tuple[str, ...] | None) -> str:
    """Leaderboard text of a pretraining declaration.

    Args:
        declared: Pretraining datasets, or `None` when undeclared.

    Returns:
        `undeclared` for `None`, `none` for an empty declaration and the keys joined by `+`
        otherwise.
    """
    if declared is None:
        return "undeclared"
    return "+".join(declared) if declared else "none"


def feature_grid(features: Features) -> str:
    """Height and width of dense feature maps written as `hxw`, empty for global features.

    Args:
        features: Features of shape (N, D) or (N, D, h, w).

    Returns:
        The grid size, for instance `14x14`, or an empty string.
    """
    if features.values.ndim != 4:
        return ""
    return "x".join(str(side) for side in features.values.shape[2:])


def _summarize(
    runs: list[dict[str, float]],
    *,
    encoder: Encoder,
    pretraining: str,
    grid: str,
    spec: TaskSpec,
    protocol: Protocol,
    budget: Budget,
    registry_version: int,
    interval: tuple[float, float],
) -> LeaderboardRow:
    """Leaderboard row aggregating the runs of one setting.

    Direct protocols report their own metrics and primary metric, and the other protocols those of
    the task. Standard deviations use one degree of freedom and are NaN for a single run.

    Args:
        runs: Metrics of every seed.
        encoder: Evaluated encoder.
        pretraining: Leaderboard text of the pretraining declaration.
        grid: Height and width of the dense feature maps, empty for global protocols.
        spec: Evaluated task.
        protocol: Protocol of the runs.
        budget: Label budget of the runs.
        registry_version: Version of the registry the task was taken from.
        interval: Bootstrap interval of the primary score, NaN bounds when disabled.

    Returns:
        The row, stamped with the current time.
    """
    if isinstance(protocol, DirectProtocol):
        names, primary = protocol.metrics, protocol.primary
    else:
        names, primary = metric_names(spec.kind, len(spec.classes)), spec.primary_metric
    values = {name: np.array([run[name] for run in runs]) for name in names}
    return LeaderboardRow(
        model=encoder.name,
        description=encoder.description,
        pretraining=pretraining,
        input_size=encoder.image_size,
        feature_grid=grid,
        task=spec.id,
        task_hash=spec.hash,
        dataset=spec.dataset,
        protocol=protocol.name,
        protocol_hash=protocol.hash,
        budget=str(budget),
        primary_metric=primary,
        runs=len(runs),
        registry_version=registry_version,
        evaluated_at=datetime.now(UTC),
        means={name: float(v.mean()) for name, v in values.items()},
        stds={name: float(v.std(ddof=1)) if len(v) > 1 else nan for name, v in values.items()},
        score_ci_low=interval[0],
        score_ci_high=interval[1],
    )


def _reusable_labels(task: Task) -> dict[str, int] | None:
    """Labels of a single label task whose samples are files, which allow reusing features.

    Args:
        task: Task bound to its data.

    Returns:
        The class index of every sample, or `None` when the task does not qualify.
    """
    if task.spec.kind not in SINGLE_LABEL or not isinstance(task.loader, FileLoader):
        return None
    return task.loader.labels()


def pending_budgets(
    spec: TaskSpec, protocol: Protocol, done: frozenset[tuple[str, ...]]
) -> list[Budget]:
    """Budgets of a protocol on a task that are not yet recorded.

    Direct protocols that are not budgeted run on the full budget only.

    Args:
        spec: Task whose budgets are listed.
        protocol: Protocol run on the task.
        done: Settings to skip, each given as task, task hash, protocol, protocol hash and budget.

    Returns:
        The budgets still to evaluate, in the order of the task.
    """
    fixed = isinstance(protocol, DirectProtocol) and not protocol.budgeted
    return [
        budget
        for budget in ((FULL,) if fixed else spec.budgets)
        if (spec.id, spec.hash, protocol.name, protocol.hash, str(budget)) not in done
    ]


def applicable(spec: TaskSpec, protocol: Protocol, encoder: Encoder) -> bool:
    """Whether a protocol applies to a task kind and to the features an encoder provides.

    Args:
        spec: Task to evaluate.
        protocol: Protocol to run.
        encoder: Encoder, which must define dense features for a dense protocol.

    Returns:
        True when the protocol handles the task kind and the encoder has the features it needs.
    """
    return spec.kind in protocol.kinds and (encoder.has_dense or not protocol.dense)


def feature_kinds(
    spec: TaskSpec,
    protocols: Sequence[Protocol],
    encoder: Encoder,
    done: frozenset[tuple[str, ...]],
) -> frozenset[bool]:
    """Kinds of features an encoder needs on a task, true standing for dense maps.

    Args:
        spec: Task to evaluate.
        protocols: Protocols to run.
        encoder: Encoder to evaluate.
        done: Settings already recorded for the encoder, which need no features.

    Returns:
        The kinds of every applicable protocol with a budget left to evaluate.
    """
    return frozenset(
        protocol.dense
        for protocol in protocols
        if applicable(spec, protocol, encoder) and pending_budgets(spec, protocol, done)
    )


class TaskFeatures:
    """Features of one task for several encoders, extracted together when first requested.

    A request for the features of one partition and kind encodes them for every encoder that
    needs that kind, reading each image once. Single label tasks whose samples are files read the
    global features held by the stores without decoding their images, and encode only the images
    some store lacks. Features stay in memory until `release` is called for their encoder or the
    object is released, so that every protocol of every encoder reuses them.

    Args:
        task: Task bound to its data.
        encoders: Encoders evaluated on the task.
        stores: Feature store of each encoder, or `None` for an encoder without one.
        needs: Kinds of features each encoder needs, true standing for dense maps.
        config: Settings giving the batch size and the device.
    """

    def __init__(
        self,
        task: Task,
        encoders: Sequence[Encoder],
        stores: Sequence[FeatureStore | None],
        needs: Sequence[frozenset[bool]],
        config: EvaluationConfig,
    ) -> None:
        self.task = task
        self.encoders = list(encoders)
        self.stores = list(stores)
        self.needs = list(needs)
        self.config = config
        complete = all(store is not None for store in self.stores)
        self.labels = _reusable_labels(task) if complete else None
        self.cache: dict[tuple[int, bool, Split], Features] = {}

    def get(self, index: int, split: Split, dense: bool) -> Features:
        """Features of one encoder on one partition, extracting them for all encoders if needed.

        Args:
            index: Position of the encoder in `encoders`.
            split: Partition whose features are requested.
            dense: Whether dense maps are requested instead of global embeddings.

        Returns:
            The features of the encoder on the partition.
        """
        if (index, dense, split) not in self.cache:
            members = [
                i
                for i, kinds in enumerate(self.needs)
                if (dense in kinds or i == index) and (i, dense, split) not in self.cache
            ]
            extracted = self._extract(members, split, dense)
            for member, features in zip(members, extracted, strict=True):
                self.cache[member, dense, split] = features
        return self.cache[index, dense, split]

    def view(self, index: int) -> Callable[[Split, bool], Features]:
        """Accessor of the features of one encoder.

        Args:
            index: Position of the encoder in `encoders`.

        Returns:
            A function of the partition and kind returning the features of that encoder.
        """
        return lambda split, dense: self.get(index, split, dense)

    def release(self, index: int) -> None:
        """Forget the features of one encoder and stop extracting them for the others.

        Args:
            index: Position of the encoder in `encoders`.
        """
        self.needs[index] = frozenset()
        for key in [key for key in self.cache if key[0] == index]:
            del self.cache[key]

    def _encode(
        self, members: Sequence[int], samples: Sequence[Sample], split: Split, dense: bool
    ) -> list[Features]:
        """Features of the given encoders on the given samples, encoded unless stored."""
        return extract_many(
            [self.encoders[i] for i in members],
            samples,
            dense=dense,
            batch_size=self.config.batch_size,
            device=torch.device(self.config.device),
            description=f"{self.task.spec.id} {split}",
            stores=[self.stores[i] for i in members],
            workers=self.config.workers,
            prefetch=self.config.prefetch,
        )

    def _extract(self, members: Sequence[int], split: Split, dense: bool) -> list[Features]:
        """Features of the given encoders on one partition, read from the stores when possible."""
        task = self.task
        if dense or self.labels is None:
            return self._encode(members, task.samples(split), split, dense)
        assert isinstance(task.loader, FileLoader)
        loader, labels = task.loader, self.labels
        stores = [store for store in (self.stores[i] for i in members) if store is not None]
        ids = task.split.ids(split)
        paths = [loader.path(loader.members(i)[0]) for i in ids]
        missing = [
            sample_id
            for sample_id, path in zip(ids, paths, strict=True)
            if any(store.get(path, False) is None for store in stores)
        ]
        if missing:
            self._encode(members, LazySamples(loader, missing), split, dense)
        results = []
        for store in stores:
            values = [store.get(path, False) for path in paths]
            results.append(
                Features(
                    values=torch.stack([value for value in values if value is not None]),
                    targets=tuple(labels[i] for i in ids),
                    ids=tuple(ids),
                    paths=tuple(paths),
                )
            )
        return results


def evaluate_task(
    encoder: Encoder,
    task: Task,
    protocols: Sequence[Protocol],
    config: EvaluationConfig,
    registry_version: int,
    *,
    store: FeatureStore | None = None,
    done: frozenset[tuple[str, ...]] = frozenset(),
    features: Callable[[Split, bool], Features] | None = None,
) -> list[LeaderboardRow]:
    """Every protocol and budget of one task, with features extracted once per partition.

    Features are taken from `store` when present and added to it otherwise, under the canonical
    path of their image. Single label tasks read stored global features without decoding their
    images. Protocols that do not apply to the task kind, dense protocols for encoders without
    dense features and budgets that cover the whole training partition are skipped, and direct
    protocols that are not budgeted run on the full budget only. Reduced budgets and stochastic
    protocols are repeated over `config.seeds` seeds. Per image records are written once every
    protocol ran, unless `config.per_image_dir` is `None`.

    Args:
        encoder: Encoder to evaluate.
        task: Task bound to its data.
        protocols: Protocols to run on the task.
        config: Execution settings.
        registry_version: Version of the registry recorded on every row.
        store: Features already encoded, read and extended in place when given.
        done: Settings to skip, each given as task, task hash, protocol, protocol hash and budget.
        features: Accessor of the features of the encoder by partition and kind, shared with
            other encoders through `TaskFeatures`. One serving this encoder alone is made when
            `None`.

    Returns:
        One leaderboard row per protocol and budget evaluated.
    """
    spec = task.spec
    device = torch.device(config.device)
    n_classes = len(spec.classes)
    if features is None:
        needs = feature_kinds(spec, protocols, encoder, done)
        features = TaskFeatures(task, [encoder], [store], [needs], config).view(0)

    rows: list[LeaderboardRow] = []
    records: list[pd.DataFrame] = []
    for protocol in protocols:
        if spec.kind not in protocol.kinds:
            continue
        if not applicable(spec, protocol, encoder):
            log.warning(
                "encoder lacks dense features, define postprocess_dense to evaluate it",
                task=spec.id,
                protocol=protocol.name,
            )
            continue
        budgets = pending_budgets(spec, protocol, done)
        if not budgets:
            log.info("already evaluated", task=spec.id, protocol=protocol.name)
            continue
        train, val, test = (features(s, protocol.dense) for s in Split)
        labels = train.labels() if spec.kind in SINGLE_LABEL else None
        n_train = len(train.targets)
        for budget in budgets:
            if not budget.is_full and budget.size(n_train, n_classes) >= n_train:
                log.info("budget covers training set", task=spec.id, budget=str(budget))
                continue
            repeats = config.seeds if protocol.stochastic or not budget.is_full else 1
            runs = []
            statistics: list[Statistic] = []
            began = time.monotonic()
            log.info(
                "fitting",
                task=spec.id,
                model=encoder.name,
                protocol=protocol.name,
                budget=str(budget),
                runs=repeats,
            )
            draws = [
                Draw(
                    seed,
                    budget_indices(budget, n_train, labels, seed),
                    validation_indices(val, budget, spec, seed),
                )
                for seed in range(repeats)
            ]
            run_began = time.monotonic()
            for seed, metrics, run_records, statistic in _repeats(
                protocol, train, val, test, spec, draws, device=device, workers=config.workers
            ):
                statistics.append(statistic)
                runs.append(metrics)
                run_records.insert(0, "protocol", protocol.name)
                run_records.insert(1, "budget", str(budget))
                run_records.insert(2, "seed", seed)
                records.append(run_records)
                if repeats > 1:
                    log.info(
                        "run finished",
                        task=spec.id,
                        model=encoder.name,
                        protocol=protocol.name,
                        budget=str(budget),
                        seed=seed,
                        seconds=round(time.monotonic() - run_began, 1),
                    )
                run_began = time.monotonic()
            interval = (
                bootstrap_interval(
                    averaged(statistics), len(test.targets), resamples=config.bootstrap
                )
                if config.bootstrap
                else (nan, nan)
            )
            summary = _summarize(
                runs,
                encoder=encoder,
                pretraining=describe(declaration(encoder, config)),
                grid=feature_grid(test) if protocol.dense else "",
                spec=spec,
                protocol=protocol,
                budget=budget,
                registry_version=registry_version,
                interval=interval,
            )
            log.info(
                "evaluated",
                task=spec.id,
                model=encoder.name,
                protocol=protocol.name,
                budget=str(budget),
                metric=summary.primary_metric,
                mean=round(summary.score, 4),
                std=round(summary.stds[summary.primary_metric], 4),
                seconds=round(time.monotonic() - began, 1),
            )
            rows.append(summary)
    if not rows:
        log.warning("no protocol applies to this task and encoder", task=spec.id)
    if records and config.per_image_dir is not None:
        write_records(config.per_image_dir, spec, encoder.name, records)
    return rows


def _prepare(spec: TaskSpec, registry: Registry, config: EvaluationConfig) -> Task | None:
    """Task bound to its data, or `None` with a warning when its split or data are missing.

    A dataset that should have been streamed but whose host failed is an error rather than a
    missing dataset, so that the task counts as failed instead of being skipped quietly. So is an
    openly downloadable dataset found neither under the data root nor on its host, since its rows
    would otherwise be missing from a run that succeeds. Only datasets obtained on request are
    skipped when absent.

    Args:
        spec: Specification of the task.
        registry: Registry the task belongs to.
        config: Settings giving the data root and whether to stream and cache datasets.

    Returns:
        The task ready to load its samples, or `None` when it cannot be evaluated.

    Raises:
        EvaluationError: If the dataset could not be streamed and has no local copy, or is openly
            downloadable and still unavailable.
    """
    if not spec.splits_sha256:
        log.warning("split file not built", task=spec.id)
        return None
    task = build_task(
        spec,
        config.data_root,
        registry=registry,
        stream=config.stream,
        cache=config.cache,
        download=config.download,
    )
    if not task.loader.available():
        error = getattr(getattr(task.loader, "files", None), "stream_error", None)
        if error is not None:
            raise EvaluationError(f"dataset {spec.dataset} could not be streamed, {error}")
        if _open(registry, spec.dataset):
            raise EvaluationError(
                f"dataset {spec.dataset} is openly downloadable but unavailable under "
                f"{config.data_root}"
            )
        log.warning("dataset not available", task=spec.id, root=str(config.data_root))
        return None
    return task


def _open(registry: Registry, key: str) -> bool:
    """Whether the registry lists a dataset as openly downloadable, `False` when it is unknown."""
    try:
        return registry.dataset(key).access is Access.OPEN
    except KeyError:
        return False


def shrink(task: Task, limit: int) -> Task:
    """Task restricted to at most `limit` evenly spaced samples of each partition.

    Args:
        task: Task to shrink.
        limit: Maximum number of samples per partition.

    Returns:
        A copy of the task with a reduced split.
    """

    def spread(ids: tuple[str, ...]) -> tuple[str, ...]:
        """Identifiers taken at a regular step from the first, truncated to `limit` entries."""
        step = max(1, len(ids) // limit)
        return ids[::step][:limit]

    split = task.split.model_copy(
        update={name: spread(getattr(task.split, name)) for name in ("train", "val", "test")}
    )
    return task.model_copy(update={"split": split})


def smoke_paths(config: EvaluationConfig) -> EvaluationConfig:
    """Configuration writing smoke test results apart from real ones.

    Args:
        config: Settings of the smoke test.

    Returns:
        A copy whose leaderboard lies in a `smoke` folder beside the original one and whose per
        image results go to a `smoke` folder beside the original folder.
    """
    leaderboard = config.leaderboard.parent / "smoke" / config.leaderboard.name
    per_image = None if config.per_image_dir is None else config.per_image_dir.parent / "smoke"
    return config.model_copy(update={"leaderboard": leaderboard, "per_image_dir": per_image})


def feature_directory(encoder: Encoder, config: EvaluationConfig) -> Path | None:
    """Directory of the features of an encoder cached under the data root, if enabled.

    Computing the fingerprint reads every weight of the encoder.

    Args:
        encoder: Encoder whose name and fingerprint name the directory.
        config: Settings giving the data root and whether the feature cache is enabled.

    Returns:
        The folder `.features/<name>-<fingerprint>` under the data root, with the first sixteen
        hexadecimal digits of the fingerprint, or `None` when the cache is disabled.
    """
    if not config.feature_cache:
        return None
    directory = config.data_root / ".features" / f"{encoder.card.name}-{encoder.fingerprint()[:16]}"
    log.info("feature cache", directory=str(directory))
    return directory


def completed(leaderboard: Leaderboard, model: str) -> frozenset[tuple[str, ...]]:
    """Settings already evaluated for a model, keyed by their task and protocol definitions.

    Args:
        leaderboard: Leaderboard to read.
        model: Name of the encoder.

    Returns:
        The task, task hash, protocol, protocol hash and budget of every row of the model.
    """
    return frozenset(
        (row.task, row.task_hash, row.protocol, row.protocol_hash, row.budget)
        for row in leaderboard.read()
        if row.model == model
    )


def task_order(specs: Iterable[TaskSpec]) -> list[TaskSpec]:
    """Tasks grouped by dataset, so that the images of a dataset are read while they are fresh.

    Datasets follow the order of their first task and tasks keep their order within a dataset.

    Args:
        specs: Tasks to order.

    Returns:
        The tasks, those of each dataset next to each other.
    """
    specs = list(specs)
    first: dict[str, int] = {}
    for position, spec in enumerate(specs):
        first.setdefault(spec.dataset, position)
    return sorted(specs, key=lambda spec: first[spec.dataset])


def evaluate(
    encoders: Encoder | Sequence[Encoder],
    config: EvaluationConfig | None = None,
    *,
    registry: Registry | None = None,
    tasks: Sequence[Task] | None = None,
    **overrides: Any,
) -> list[LeaderboardRow]:
    """Evaluate one or several encoders and record the results on the leaderboard.

    Settings come from `config` updated by keyword `overrides`, for instance
    `evaluate(encoder, exclude_datasets=("etis",))`. The pretraining datasets declared by each
    encoder are added to those of the configuration, so every encoder may skip different tasks.
    Explicit `tasks` bypass the registry selection. Tasks whose split is not built, or whose
    dataset is obtained on request and absent, are skipped with a warning, while an openly
    downloadable dataset that cannot be read makes its tasks fail.

    Tasks run one after the other, grouped by dataset, and every encoder that keeps a task is
    evaluated on it before the next task starts. The images of each partition are read once per
    group of at most `models_together` encoders and handed to every encoder of the group, so a
    streamed dataset is downloaded once per group, and the encoders of a group must fit on the
    device together. The features of an encoder are released once it is scored. The rows of each
    task are written to the leaderboard as soon as an encoder finishes it, and pending features are
    flushed to the feature cache after every task.

    Args:
        encoders: Encoder, or encoders with distinct names, to evaluate.
        config: Base settings, the defaults of `EvaluationConfig` when `None`.
        registry: Registry of datasets and tasks, read with `load_registry` when `None`.
        tasks: Tasks bound to their data to evaluate instead of the registry selection.
        **overrides: Fields of `EvaluationConfig` replacing those of `config`.

    Returns:
        The leaderboard rows of every encoder on every task evaluated.

    Raises:
        pydantic.ValidationError: If the settings or the metadata of an encoder are invalid.
        ValueError: If no encoder is given, two encoders share a name, or a protocol, a task
            pattern or an excluded dataset key is unknown.
        EvaluationError: If some tasks failed, once every other task has been recorded.
    """
    models = [encoders] if isinstance(encoders, Encoder) else list(encoders)
    if not models:
        raise ValueError("no encoder to evaluate")
    names = [model.card.name for model in models]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"encoders must have distinct names, repeated {', '.join(repeated)}")
    base = (config or EvaluationConfig()).model_dump()
    config = EvaluationConfig.model_validate(base | overrides)
    protocols = resolve_protocols(config.protocols)
    registry = registry or load_registry()
    if config.limit is not None:
        config = smoke_paths(config)
        log.warning("smoke test on a few samples per partition", limit=config.limit)
    if config.preprocess_on_device and torch.device(config.device).type != "cpu":
        for model in models:
            model.preprocess_device = config.device
    configs = [
        config.model_copy(update={"pretrained_on": declaration(model, config) or ()})
        for model in models
    ]
    leaderboard = Leaderboard(config.leaderboard)
    done = [
        completed(leaderboard, name) if config.resume else frozenset[tuple[str, ...]]()
        for name in names
    ]
    if tasks is not None:
        pending: list[Task | TaskSpec] = list(tasks)
        members = {id(item): list(range(len(models))) for item in pending}
    else:
        selections = [{spec.id for spec in select_tasks(registry, own)} for own in configs]
        chosen = [spec for spec in registry.tasks if any(spec.id in s for s in selections)]
        ordered = task_order(chosen)
        pending = list(ordered)
        members = {
            id(spec): [i for i, s in enumerate(selections) if spec.id in s] for spec in ordered
        }
    log.info("evaluation started", models=names, tasks=len(pending))
    rows: list[LeaderboardRow] = []
    failed: list[str] = []
    stores = [
        FeatureStore(feature_directory(model, own))
        for model, own in zip(models, configs, strict=True)
    ]
    for item in pending:
        name = item.spec.id if isinstance(item, Task) else item.id
        indices = members[id(item)]
        started = time.monotonic()
        try:
            task = item if isinstance(item, Task) else _prepare(item, registry, config)
        except Exception:
            log.exception("task failed", task=name)
            failed.append(name)
            continue
        if task is None:
            continue
        if config.limit is not None:
            task = shrink(task, config.limit)
        lost = len(failed)
        for group in batched(indices, config.models_together or max(len(indices), 1), strict=False):
            needs = [feature_kinds(task.spec, protocols, models[i], done[i]) for i in group]
            shared = TaskFeatures(
                task, [models[i] for i in group], [stores[i] for i in group], needs, config
            )
            for position, index in enumerate(group):
                try:
                    task_rows = evaluate_task(
                        models[index],
                        task,
                        protocols,
                        configs[index],
                        registry.version,
                        store=stores[index],
                        done=done[index],
                        features=shared.view(position),
                    )
                except Exception:
                    log.exception("task failed", task=name, model=names[index])
                    failed.append(f"{name} ({names[index]})" if len(models) > 1 else name)
                    continue
                finally:
                    stores[index].flush()
                    shared.release(position)
                leaderboard.upsert(task_rows)
                rows.extend(task_rows)
        seconds = round(time.monotonic() - started)
        log.info(
            "task finished",
            task=name,
            models=len(indices),
            failed=len(failed) - lost,
            seconds=seconds,
        )
    log.info("evaluation finished", models=names, rows=len(rows), failed=len(failed))
    if failed:
        raise EvaluationError(f"tasks failed after the others were recorded: {failed}")
    return rows
