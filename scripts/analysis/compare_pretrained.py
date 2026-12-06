"""Issue 8 analysis: what in-domain pretraining on REAL-Colon adds to DINOv2.

Reads the published leaderboard and the leaderboards written by the evaluation units, keeps the
current rows, and compares models under identical task, protocol and budget definitions:

1. Each candidate against its starting encoder, `dinov2-vitb14`, or `dinov2-vitb14-448` for rows
   at 448 pixels, setting by setting, with the 95% bootstrap intervals of both. A difference
   counts as clear when the two intervals do not overlap, a conservative reading.
2. The domain effect: each REAL-Colon run against its natural image control, the same recipe
   and number of steps on other images (`realcolon-vitb14-X` minus `natural-vitb14-X`).
3. Both summarised per task family and label budget group, and every model placed among all
   current models with the main protocol at the full budget, its score scaled between the
   untrained ResNet-50 (0) and the best model of the setting (1), as in the draft of issue 51.

Usage:
    python scripts/analysis/compare_pretrained.py results/leaderboard.csv UNIT_LEADERBOARDS...
"""

import argparse
import csv
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

MAIN_PROTOCOL = {"cls": "linear", "ordinal": "linear", "seg": "linear_seg", "det": "linear_det"}
"""Protocol whose score places a model on each task family."""

FLOOR = {224: "random-resnet50", 448: "random-resnet50-448"}
"""Untrained reference scaled to 0 at each input size."""

CONTEXT = (
    "dinov2-vitb14",
    "dinov2-vitb14-448",
    "dinov2-vitl14",
    "gastronet-resnet50",
    "gastronet-resnet50-448",
    "endovit-vitb16",
    "endossl-colon-vitb16",
    "imagenet-dino-vitb16",
)
"""Published models shown beside the candidates in the placement table."""

Key = tuple[str, str, str, str]
Row = dict[str, str]
Record = dict[str, str | float | int]


def family(task: str) -> str:
    """Task family, the part of a task identifier before the slash."""
    return task.split("/", 1)[0]


def budget_group(budget: str) -> str:
    """The full label budget, or every reduced one together."""
    return "full" if budget == "full" else "reduced"


def read(paths: list[Path]) -> dict[Key, Row]:
    """Current rows keyed by model, task, protocol and budget; later files win.

    Args:
        paths: Leaderboard files.

    Returns:
        The rows with a score under the current task and protocol definitions.
    """
    rows: dict[Key, Row] = {}
    for path in paths:
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("current", "True") in ("False", "false") or not row["score"]:
                    continue
                rows[(row["model"], row["task"], row["protocol"], row["budget"])] = row
    return rows


def number(row: Row, key: str) -> float | None:
    """A numeric column of a row, or `None` when it is empty or absent."""
    try:
        return float(row[key])
    except (KeyError, ValueError):
        return None


def compare(rows: dict[Key, Row], pairs: list[tuple[str, str]]) -> list[Record]:
    """Score differences of each model against its reference, setting by setting.

    Args:
        rows: Current leaderboard rows.
        pairs: Model and reference names.

    Returns:
        One record per setting both models were evaluated on.
    """
    out: list[Record] = []
    for model, ref in pairs:
        for (name, task, protocol, budget), row in rows.items():
            if name != model or (ref, task, protocol, budget) not in rows:
                continue
            base = rows[(ref, task, protocol, budget)]
            a, b = number(row, "score"), number(base, "score")
            if a is None or b is None:
                continue
            lo_a, hi_a = number(row, "score_ci_low"), number(row, "score_ci_high")
            lo_b, hi_b = number(base, "score_ci_low"), number(base, "score_ci_high")
            intervals = ""
            if lo_a is not None and hi_a is not None and lo_b is not None and hi_b is not None:
                intervals = "win" if lo_a > hi_b else "loss" if hi_a < lo_b else "overlap"
            out.append(
                {
                    "model": model,
                    "reference": ref,
                    "task": task,
                    "family": family(task),
                    "protocol": protocol,
                    "budget": budget,
                    "metric": row["primary_metric"],
                    "score": a,
                    "reference_score": b,
                    "difference": a - b,
                    "intervals": intervals,
                }
            )
    return out


def summarise(records: list[Record]) -> list[Record]:
    """Mean difference, wins and clear wins and losses per model, family and budget group."""
    groups: dict[tuple[str, str, str], list[Record]] = defaultdict(list)
    for r in records:
        groups[(str(r["model"]), str(r["family"]), budget_group(str(r["budget"])))].append(r)
    lines: list[Record] = []
    for (model, fam, group), items in sorted(groups.items()):
        diffs = [float(r["difference"]) for r in items]
        lines.append(
            {
                "model": model,
                "family": fam,
                "budgets": group,
                "settings": len(items),
                "mean_difference": st.mean(diffs),
                "median_difference": st.median(diffs),
                "wins": sum(d > 0 for d in diffs),
                "clear_wins": sum(r["intervals"] == "win" for r in items),
                "clear_losses": sum(r["intervals"] == "loss" for r in items),
            }
        )
    return lines


def placed(rows: dict[Key, Row]) -> tuple[list[Record], list[str], dict[tuple[str, str], str]]:
    """Floor-normalised mean per family at the full budget with the main protocol, and ranks.

    Args:
        rows: Current leaderboard rows.

    Returns:
        One record per model, the family and size columns, and each model's rank per column.
    """
    by_setting: dict[tuple[str, int], dict[str, float]] = defaultdict(dict)
    for (model, task, protocol, budget), row in rows.items():
        if budget != "full" or MAIN_PROTOCOL.get(family(task)) != protocol:
            continue
        size = 448 if model.endswith("-448") else 224
        score = number(row, "score")
        if score is not None and (size == 224 or family(task) in ("seg", "det")):
            by_setting[(task, size)][model] = score
    norm: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (task, size), scores in by_setting.items():
        floor, top = scores.get(FLOOR[size]), max(scores.values())
        if floor is None or top - floor <= 1e-9:
            continue
        for model, score in scores.items():
            norm[model][f"{family(task)}@{size}"].append((score - floor) / (top - floor))
    table: list[Record] = []
    for model, columns in norm.items():
        entry: Record = {"model": model}
        entry.update({column: st.mean(values) for column, values in columns.items()})
        table.append(entry)
    keys = sorted({k for e in table for k in e if k != "model"})
    ranks = {}
    for k in keys:
        ordered = sorted((e for e in table if k in e), key=lambda e: -float(e[k]))
        for i, e in enumerate(ordered, 1):
            ranks[(str(e["model"]), k)] = f"{float(e[k]):7.3f} ({i:2d}/{len(ordered):2d})"
    return table, keys, ranks


def write(path: Path, records: list[Record]) -> None:
    """Write records as CSV with the union of their keys as columns."""
    if not records:
        return
    with path.open("w", newline="") as handle:
        fields = list(dict.fromkeys(k for r in records for k in r))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def show(title: str, records: list[Record]) -> None:
    """Print a summary table."""
    print(f"\n== {title} (mean difference, wins / settings, clear wins, clear losses)")
    for s in summarise(records):
        print(
            f"{s['model']!s:38s} {s['family']!s:8s} {s['budgets']!s:8s} "
            f"{float(s['mean_difference']):+.4f} {s['wins']:>3}/{s['settings']!s:<3} "
            f"clear +{s['clear_wins']} -{s['clear_losses']}"
        )


def main() -> None:
    """Read the leaderboards, write the comparisons as CSV and print their summaries."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("leaderboards", nargs="+", type=Path)
    parser.add_argument("--models", default=r"^(realcolon|natural)-", help="candidate regex")
    parser.add_argument("--out", type=Path, default=Path("runs/analysis/compare"))
    args = parser.parse_args()
    rows = read(args.leaderboards)
    candidates = sorted({m for (m, *_rest) in rows if re.search(args.models, m)})
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(rows)} current rows, candidates: {', '.join(candidates) or 'none'}")

    starting = [
        (m, "dinov2-vitb14-448" if m.endswith("-448") else "dinov2-vitb14") for m in candidates
    ]
    pairs = compare(rows, starting)
    write(args.out / "paired.csv", pairs)
    write(args.out / "summary.csv", summarise(pairs))
    show("against the starting encoder", pairs)

    controls = [
        ("realcolon-" + m.removeprefix("natural-"), m)
        for m in candidates
        if m.startswith("natural-")
    ]
    effect = compare(rows, controls)
    if effect:
        write(args.out / "domain_effect.csv", effect)
        show("domain effect: REAL-Colon run minus its natural image control", effect)

    table, keys, ranks = placed(rows)
    write(args.out / "placed.csv", table)
    print("\n== full budget, main protocol, scaled from the untrained ResNet-50 to the best")
    print(f"{'model':38s} " + " ".join(f"{k:>16s}" for k in keys))
    for model in sorted({str(e["model"]) for e in table} & {*candidates, *CONTEXT}):
        print(f"{model:38s} " + " ".join(ranks.get((model, k), f"{'':>16s}") for k in keys))


if __name__ == "__main__":
    main()
