"""How much pretraining helps each task, and on which images, from the measured settings.

The ratings measure every model of every full budget setting on the same test images, and keep
the measurements with `save_settings`. This module reads them back and adds three analyses that
need no new features.

Pretraining gains are read along controlled contrasts, pairs of encoders that differ in one
respect: an untrained network against the same architecture pretrained, labels against self
supervision on the same data, and endoscopy data against natural images under the same objective,
including the two endoscopy models that continue an ImageNet checkpoint of the same network. A
gain is the difference of the primary metric, oriented so that positive favours the second encoder
and divided by the range of the metric, with the paired bootstrap of the ratings for its p value
and Holm's correction over the settings of a contrast. The leaderboard gives the same gains at
every label budget, from the 224 pixel encoders, which tells whether pretraining stands in for
labels or adds what labels cannot.

Error consistency, the kappa of Geirhos et al. (2020), tells whether two encoders fail on the same
images beyond what their accuracies imply. Encoders whose pretraining adds something new to a task
make errors of their own and agree less.

Image difficulty comes from a Rasch model fitted to which encoder gets which image right, with a
small ridge penalty that keeps the fit finite when an image or an encoder is always right or
always wrong. Images every encoder misses are candidates for label noise or ambiguity, images
only pretrained encoders get right show what pretraining brings, and a task where the pretrained
encoders rarely disagree separates them on few images.

Segmentation records hold a value of the primary metric per image rather than a verdict, so an
image counts as solved there when that value reaches `SOLVED`, and its consistency is the
correlation of the per image values. Detection records give neither, and detection enters the
gains alone.
"""

import argparse
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import expit

from find_those_polyps.evaluation.ratings import (
    MAIN,
    SETTINGS,
    Setting,
    holm,
    load_settings,
    metric_range,
    normal_p,
)
from find_those_polyps.logging import get_logger
from find_those_polyps.metrics import prefers_higher
from find_those_polyps.tasks.schema import TaskSpec

log = get_logger(__name__)

SOLVED = 0.5
"""Value of the primary metric from which a segmented image counts as solved."""

PENALTY = 0.1
"""Ridge penalty of the Rasch model, on abilities and difficulties alike."""

MAJORITY = 0.5
"""Share of pretrained encoders that must get an image right for pretraining to solve it."""

HARDEST = 20
"""Images listed per setting among those every encoder misses."""


@dataclass(frozen=True)
class Contrast:
    """Two encoders that differ in one respect of their pretraining.

    Attributes:
        name: Short name of the contrast.
        base: Leaderboard name of the first encoder, without the suffix of its input size.
        other: Leaderboard name of the second encoder, whose advantage the gain measures.
        isolates: What the contrast changes, for the summary.
    """

    name: str
    base: str
    other: str
    isolates: str


CONTRASTS = (
    Contrast("rn50 labels", "random-resnet50", "imagenet-resnet50", "ImageNet labels"),
    Contrast("rn50 dino", "random-resnet50", "imagenet-dino-resnet50", "ImageNet, no labels"),
    Contrast(
        "rn50 labels vs dino", "imagenet-dino-resnet50", "imagenet-resnet50", "labels over DINO"
    ),
    Contrast(
        "rn50 endoscopy dino",
        "imagenet-dino-resnet50",
        "gastronet-resnet50",
        "endoscopy over ImageNet, DINO",
    ),
    Contrast(
        "rn50 endoscopy vs labels",
        "imagenet-resnet50",
        "gastronet-resnet50",
        "endoscopy DINO over ImageNet labels",
    ),
    Contrast("vitb labels", "random-vitb16", "imagenet-deit3-vitb16", "ImageNet labels"),
    Contrast("vitb dino", "random-vitb16", "imagenet-dino-vitb16", "ImageNet, DINO"),
    Contrast("vitb mae", "random-vitb16", "imagenet-mae-vitb16", "ImageNet, MAE"),
    Contrast("vitb mocov3", "random-vitb16", "imagenet-mocov3-vitb16", "ImageNet, MoCo v3"),
    Contrast("vitb biomedclip", "random-vitb16", "biomedclip-vitb16", "biomedical image text"),
    Contrast(
        "vitb mae to endovit",
        "imagenet-mae-vitb16",
        "endovit-vitb16",
        "endoscopy MAE continuing ImageNet MAE",
    ),
    Contrast(
        "vitb dino to endossl",
        "imagenet-dino-vitb16",
        "endossl-colon-vitb16",
        "colonoscopy MSN continuing ImageNet DINO",
    ),
    Contrast(
        "architecture untrained", "random-resnet50", "random-vitb16", "ViT-B/16 over ResNet-50"
    ),
    Contrast(
        "architecture labels",
        "imagenet-resnet50",
        "imagenet-deit3-vitb16",
        "ViT-B/16 over ResNet-50, ImageNet labels",
    ),
)
"""Controlled contrasts, read wherever both encoders have records."""

_SIZE = re.compile(r"-\d{3}$")


def strip(model: str) -> str:
    """Name of a model without the suffix of its input size.

    Args:
        model: Leaderboard name.

    Returns:
        The name shared by the size variants of the model.
    """
    return _SIZE.sub("", model)


def _position(setting: Setting, name: str) -> int | None:
    """Row of a model in a setting by its name without size, None when absent."""
    rows = [i for i, model in enumerate(setting.models) if strip(model) == name]
    return rows[0] if rows else None


def outcomes(setting: Setting) -> NDArray[np.bool_] | None:
    """Whether each model gets each image right, of shape `(M, N)`.

    Args:
        setting: Measured setting.

    Returns:
        The verdicts of the records, or for per image metrics whether the value of the primary
        metric reaches `SOLVED`, and None for settings that give neither.
    """
    if setting.wrong is not None:
        return np.asarray(~setting.wrong, dtype=bool)
    values = setting.metrics[setting.primary].images
    if values is None:
        return None
    reached = values >= SOLVED if prefers_higher(setting.primary) else values <= SOLVED
    return np.asarray(reached & np.isfinite(values), dtype=bool)


def error_consistency(right_a: NDArray[np.bool_], right_b: NDArray[np.bool_]) -> float:
    """Kappa of the agreement of two models on which images they get right.

    Args:
        right_a: Whether the first model gets each image right.
        right_b: Whether the second model gets each image right.

    Returns:
        Observed minus expected agreement over one minus expected agreement, where the expected
        agreement is that of independent models of the same accuracies, NaN when it is one.
    """
    p_a, p_b = float(right_a.mean()), float(right_b.mean())
    expected = p_a * p_b + (1 - p_a) * (1 - p_b)
    if expected >= 1:
        return float("nan")
    observed = float(np.mean(right_a == right_b))
    return (observed - expected) / (1 - expected)


def _similarity(setting: Setting, a: int, b: int) -> tuple[str, float]:
    """Error consistency of two models of a setting, or the correlation of per image values."""
    if setting.wrong is not None:
        right = ~setting.wrong
        return "kappa", error_consistency(right[a], right[b])
    values = setting.metrics[setting.primary].images
    if values is None:
        return "", float("nan")
    x, y = values[a], values[b]
    finite = np.isfinite(x) & np.isfinite(y)
    if finite.sum() < 3 or np.std(x[finite]) == 0 or np.std(y[finite]) == 0:
        return "correlation", float("nan")
    return "correlation", float(np.corrcoef(x[finite], y[finite])[0, 1])


def consistency(
    settings: Sequence[Setting], contrasts: Sequence[Contrast] = CONTRASTS
) -> pd.DataFrame:
    """Error consistency of the encoders of every contrast on every setting.

    Each value comes with the median over every pair of pretrained encoders of the setting, so
    that a contrast can be read against how alike encoders of the setting usually are.

    Args:
        settings: Measured settings.
        contrasts: Contrasts to read.

    Returns:
        One row per setting and contrast whose two encoders have records.
    """
    rows = []
    for setting in settings:
        pretrained = np.flatnonzero(setting.pretrained)
        typical = [_similarity(setting, int(a), int(b))[1] for a, b in combinations(pretrained, 2)]
        median = float(np.nanmedian(typical)) if np.isfinite(typical).any() else float("nan")
        for contrast in contrasts:
            a, b = _position(setting, contrast.base), _position(setting, contrast.other)
            if a is None or b is None:
                continue
            measure, value = _similarity(setting, a, b)
            if not measure:
                continue
            rows.append(
                {
                    "task": setting.task,
                    "protocol": setting.protocol,
                    "family": setting.family,
                    "contrast": contrast.name,
                    "base": setting.models[a],
                    "other": setting.models[b],
                    "measure": measure,
                    "value": value,
                    "typical": median,
                }
            )
    return pd.DataFrame(rows)


def rasch(
    right: NDArray[np.bool_], penalty: float = PENALTY
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Abilities of the models and difficulties of the images under a Rasch model.

    The probability that model `m` gets image `i` right is the logistic of the ability of `m`
    minus the difficulty of `i`, fitted by penalized maximum likelihood.

    Args:
        right: Whether each model gets each image right, of shape `(M, N)`.
        penalty: Ridge penalty on abilities and difficulties.

    Returns:
        The abilities, of shape `(M,)`, and the difficulties, of shape `(N,)`.
    """
    m, n = right.shape
    target = right.astype(np.float64)

    def objective(x: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        ability, difficulty = x[:m], x[m:]
        z = ability[:, None] - difficulty[None, :]
        loss = np.logaddexp(0.0, np.where(right, -z, z)).sum()
        loss += 0.5 * penalty * (ability @ ability + difficulty @ difficulty)
        residual = expit(z) - target
        gradient = np.concatenate(
            [residual.sum(axis=1) + penalty * ability, -residual.sum(axis=0) + penalty * difficulty]
        )
        return float(loss), gradient

    fitted = minimize(objective, np.zeros(m + n), jac=True, method="L-BFGS-B")
    return fitted.x[:m], fitted.x[m:]


def difficulty(settings: Sequence[Setting]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Image difficulty, encoder ability and the images every encoder misses.

    Args:
        settings: Measured settings.

    Returns:
        One row per setting with the shares of images that every encoder misses, that every
        encoder gets right, references included, that the references all miss while most
        pretrained encoders get right, and on which pretrained encoders disagree, with the spread
        of the difficulties. One row per setting and model with its ability. The hardest images
        every encoder misses, at most `HARDEST` per setting.
    """
    summary, abilities, hardest = [], [], []
    for setting in settings:
        right = outcomes(setting)
        if right is None or right.shape[0] < 2:
            continue
        pretrained = setting.pretrained
        missed = ~right.any(axis=0)
        references = right[~pretrained] if (~pretrained).any() else None
        trained = right[pretrained]
        share = trained.mean(axis=0) if len(trained) else np.zeros(right.shape[1])
        only = (
            (~references.any(axis=0)) & (share >= MAJORITY)
            if references is not None
            else np.zeros(right.shape[1], dtype=bool)
        )
        split = (share > 0) & (share < 1)
        ability, hardness = rasch(right)
        summary.append(
            {
                "task": setting.task,
                "protocol": setting.protocol,
                "family": setting.family,
                "images": setting.n,
                "models": len(setting.models),
                "missed_by_all": float(missed.mean()),
                "solved_by_all": float(right.all(axis=0).mean()),
                "pretraining_only": float(only.mean()) if references is not None else np.nan,
                "pretrained_disagree": float(split.mean()),
                "difficulty_spread": float(np.std(hardness)),
            }
        )
        for model, value in zip(setting.models, ability, strict=True):
            abilities.append(
                {
                    "task": setting.task,
                    "protocol": setting.protocol,
                    "model": model,
                    "ability": value,
                }
            )
        ids = setting.sample_ids or tuple(str(i) for i in range(setting.n))
        for i in np.flatnonzero(missed)[np.argsort(-hardness[missed])][:HARDEST]:
            hardest.append(
                {
                    "task": setting.task,
                    "protocol": setting.protocol,
                    "sample_id": ids[i],
                    "difficulty": float(hardness[i]),
                }
            )
    return pd.DataFrame(summary), pd.DataFrame(abilities), pd.DataFrame(hardest)


def gains(settings: Sequence[Setting], contrasts: Sequence[Contrast] = CONTRASTS) -> pd.DataFrame:
    """Gain of the second encoder of every contrast on every full budget setting.

    Args:
        settings: Measured settings.
        contrasts: Contrasts to read.

    Returns:
        One row per setting and contrast, with the oriented difference of the primary metric,
        that difference over the range of the metric, its p value from the paired bootstrap and
        whether Holm's correction over the settings of the contrast keeps it.
    """
    rows = []
    for setting in settings:
        measured = setting.metrics[setting.primary]
        sign = 1.0 if prefers_higher(setting.primary) else -1.0
        width = metric_range(setting.primary, setting.kind, setting.n_classes)
        for contrast in contrasts:
            a, b = _position(setting, contrast.base), _position(setting, contrast.other)
            if a is None or b is None:
                continue
            gain = sign * float(measured.points[b] - measured.points[a])
            paired = sign * (measured.draws[b] - measured.draws[a])
            error = float(np.std(paired, ddof=1)) if paired.size > 1 else float("nan")
            rows.append(
                {
                    "task": setting.task,
                    "protocol": setting.protocol,
                    "family": setting.family,
                    "primary": setting.primary,
                    "contrast": contrast.name,
                    "base": setting.models[a],
                    "other": setting.models[b],
                    "gain": gain,
                    "relative_gain": gain / width,
                    "p_value": normal_p(gain, error),
                }
            )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["resolved"] = False
    for _, group in frame.groupby("contrast"):
        frame.loc[group.index, "resolved"] = holm(group["p_value"].tolist())
    return frame


def budget_gains(
    board: pd.DataFrame,
    specs: Mapping[str, TaskSpec],
    contrasts: Sequence[Contrast] = CONTRASTS,
) -> pd.DataFrame:
    """Gain of the second encoder of every contrast at every label budget, from the leaderboard.

    Only the 224 pixel encoders of the main protocols enter, so that each contrast compares one
    pair at every budget.

    Args:
        board: Leaderboard table.
        specs: Task specifications by identifier.
        contrasts: Contrasts to read.

    Returns:
        One row per task, protocol, budget and contrast with the oriented gain over the range of
        the primary metric.
    """
    if "current" in board.columns:
        board = board[board["current"].astype(bool)]
    rows = board[
        board["protocol"].isin(MAIN) & (board["input_size"] == 224) & board["score"].notna()
    ]
    scores = rows.set_index(["task", "protocol", "budget", "model"])["score"]
    scores = scores[~scores.index.duplicated(keep="last")]
    table = scores.unstack("model")
    found = []
    for key, values in table.iterrows():
        task, protocol, budget = (str(part) for part in cast("tuple[object, ...]", key))
        spec = specs.get(task)
        if spec is None:
            continue
        primary = str(rows.loc[rows["task"] == task, "primary_metric"].iloc[0])
        sign = 1.0 if prefers_higher(primary) else -1.0
        width = metric_range(primary, spec.kind, len(spec.classes))
        for contrast in contrasts:
            base, other = values.get(contrast.base), values.get(contrast.other)
            if base is None or other is None or not (np.isfinite(base) and np.isfinite(other)):
                continue
            found.append(
                {
                    "task": task,
                    "protocol": protocol,
                    "budget": budget,
                    "contrast": contrast.name,
                    "relative_gain": sign * float(other - base) / width,
                }
            )
    return pd.DataFrame(found)


_KINDS = {"full": 0, "frac": 1, "n": 2, "shots": 3}


def budget_order(budget: str) -> tuple[int, float]:
    """Sort key of a label budget, from the full budget down to the fewest labels.

    Args:
        budget: Budget as the leaderboard writes it, such as `full`, `frac:0.1` or `shots:5`.

    Returns:
        The rank of its kind, full, fractions, counts and then shots, and minus its size.
    """
    kind, _, size = budget.partition(":")
    return _KINDS.get(kind, len(_KINDS)), -float(size) if size else 0.0


def _table(frame: pd.DataFrame, digits: int = 3) -> list[str]:
    """Markdown lines of a small table."""
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "|" + "---|" * len(frame.columns)
    lines = [header, rule]
    for row in frame.itertuples(index=False):
        cells = [f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def render(
    gain: pd.DataFrame,
    budgets: pd.DataFrame,
    agreement: pd.DataFrame,
    summary: pd.DataFrame,
    contrasts: Sequence[Contrast] = CONTRASTS,
) -> str:
    """Markdown summary of the analyses.

    Args:
        gain: Output of `gains`.
        budgets: Output of `budget_gains`.
        agreement: Output of `consistency`.
        summary: First output of `difficulty`.
        contrasts: Contrasts, for what each isolates.

    Returns:
        The summary, with a closing newline.
    """
    lines = ["# Pretraining gains and image analyses", ""]
    isolates = {c.name: c.isolates for c in contrasts}
    if not gain.empty:
        lines += [
            "## Gains at the full budget",
            "",
            "Gain of the second encoder over the range of the primary metric, median over the "
            "settings of the main protocols, with the share of settings where Holm's correction "
            "finds the second encoder better or worse.",
            "",
        ]
        main = gain[gain["protocol"].isin(MAIN)]
        rows = []
        for name, group in main.groupby("contrast", sort=False):
            rows.append(
                {
                    "contrast": name,
                    "isolates": isolates.get(str(name), ""),
                    "settings": len(group),
                    "median gain": float(group["relative_gain"].median()),
                    "better": float((group["resolved"] & (group["gain"] > 0)).mean()),
                    "worse": float((group["resolved"] & (group["gain"] < 0)).mean()),
                }
            )
        lines += [*_table(pd.DataFrame(rows)), ""]
        by_family = main.pivot_table(
            index="contrast", columns="family", values="relative_gain", aggfunc="median", sort=False
        )
        lines += ["Median gain by family.", "", *_table(by_family.reset_index()), ""]
    if not budgets.empty:
        lines += [
            "## Gains over label budgets",
            "",
            "Median gain over tasks at every budget of the 224 pixel encoders.",
            "",
        ]
        curve = budgets.pivot_table(
            index="contrast", columns="budget", values="relative_gain", aggfunc="median", sort=False
        )
        curve = curve[sorted(curve.columns, key=lambda b: budget_order(str(b)))]
        lines += [*_table(curve.reset_index()), ""]
    if not agreement.empty:
        lines += [
            "## Error consistency",
            "",
            "Median over settings of the kappa of the two encoders, or the correlation of their "
            "per image values for segmentation, next to the median over pairs of pretrained "
            "encoders of the same settings.",
            "",
        ]
        table = agreement.groupby(["contrast", "measure"], sort=False)[
            ["value", "typical"]
        ].median()
        lines += [*_table(table.reset_index()), ""]
    if not summary.empty:
        lines += [
            "## Images",
            "",
            "Shares of the test images of each setting of the main protocols.",
            "",
        ]
        columns = [
            "task",
            "protocol",
            "missed_by_all",
            "solved_by_all",
            "pretraining_only",
            "pretrained_disagree",
        ]
        shown = summary[summary["protocol"].isin(MAIN)][columns]
        lines += [*_table(shown), ""]
    return "\n".join(lines)


def write(tables: Mapping[str, pd.DataFrame], text: str, directory: Path) -> list[Path]:
    """Write the tables as CSV files and the summary as Markdown.

    Args:
        tables: Tables by file stem.
        text: Markdown summary.
        directory: Destination folder, created when missing.

    Returns:
        The written paths.
    """
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in tables.items():
        path = directory / f"{name}.csv"
        table.round(4).to_csv(path, index=False, lineterminator="\n")
        paths.append(path)
    summary = directory / "analysis.md"
    summary.write_text(text, encoding="utf-8", newline="\n")
    return [*paths, summary]


def main(argv: list[str] | None = None) -> int:
    """Run the image analyses on the settings kept by the ratings.

    Args:
        argv: Command line arguments without the program name, `sys.argv[1:]` when `None`.

    Returns:
        0 once the analyses are written.

    Raises:
        SystemExit: If the arguments are invalid or the settings or leaderboard are missing, with
            status 2.
    """
    from find_those_polyps.evaluation.runner import EvaluationConfig
    from find_those_polyps.logging import configure_logging
    from find_those_polyps.registry.store import load_registry

    parser = argparse.ArgumentParser(prog="find-those-polyps images", description=__doc__)
    default = EvaluationConfig.model_fields["leaderboard"].default
    parser.add_argument("--leaderboard", type=Path, default=default, help=f"default {default}")
    parser.add_argument(
        "--ratings",
        type=Path,
        default=Path("results/ratings"),
        help=f"folder holding the {SETTINGS} of a ratings run, default results/ratings",
    )
    parser.add_argument("--output", type=Path, default=Path("results/analysis"))
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    path = args.ratings / SETTINGS
    if not path.exists():
        parser.error(f"no settings at {path}, run the ratings first")
    if not args.leaderboard.exists():
        parser.error(f"no leaderboard at {args.leaderboard}")
    settings = load_settings(path)
    specs = {spec.id: spec for spec in load_registry(check=False).tasks}
    gain = gains(settings)
    budgets = budget_gains(pd.read_csv(args.leaderboard, low_memory=False), specs)
    agreement = consistency(settings)
    summary, abilities, hardest = difficulty(settings)
    log.info("analysed settings", settings=len(settings), contrasts=gain["contrast"].nunique())
    tables = {
        "gains": gain,
        "budget_gains": budgets,
        "consistency": agreement,
        "images": summary,
        "abilities": abilities,
        "hardest": hardest,
    }
    for written in write(tables, render(gain, budgets, agreement, summary), args.output):
        print(f"wrote {written}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
