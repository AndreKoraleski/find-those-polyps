"""Issue 11: what low level factor drives the AI-KODA grades.

Reads the frames and labels of AI-KODA and the canonical splits of the benchmark, then measures
how far the file name source, the position in the video and plain image statistics predict the
OV and VM grades on the test partition, with the quadratic kappa of the benchmark. A logistic
regression is fitted on the training and validation partitions of each task.

Usage:
    python scripts/analysis/aikoda_statistics.py DATASET_DIR [--splits DIR] [--report FILE]

DATASET_DIR is the `Dataset` folder of the AI-KODA archive, holding `images` and `labels`.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SPLITS = Path("src/find_those_polyps/registry/data/splits")
"""Canonical split files of the benchmark."""

COLOUR = ["r", "g", "b", "hue", "sat", "val"]
"""Mean colour statistics."""

COLOUR_SPREAD = [*COLOUR, "r_std", "g_std", "b_std", "dark", "bright", "g_over_r", "yellow"]
"""Colour statistics with their spread and the shares of dark, bright and yellow pixels."""


def second_grade(labels: object, scale: str) -> int:
    """Grade of a scale in the `labels` column of `labels2.csv`, or -1 when absent."""
    if not isinstance(labels, str):
        return -1
    match = re.search(rf"{scale}score(\d)", labels)
    return int(match.group(1)) if match else -1


def read_labels(data: Path) -> pd.DataFrame:
    """Grades, file name source, patient and position in the video of every frame.

    Args:
        data: The `Dataset` folder of the archive.

    Returns:
        One row per frame, with the grades of both label files.
    """
    table = pd.read_csv(data / "labels" / "labels1.csv").dropna(subset=["Filenames"])
    table = table[table["Filenames"].str.endswith(".jpg")].copy()
    table["ov"] = table[[f"OVscore{i}" for i in range(4)]].to_numpy().argmax(1)
    table["vm"] = table[[f"VMscore{i}" for i in range(4)]].to_numpy().argmax(1)
    table["source"] = table["Filenames"].str.split("_").str[0]
    table["patient"] = table["Filenames"].str.extract(r"_([^_]+)___")[0]
    parts = table["Filenames"].str.extract(r"___(\d+)-(\d+)-(\d+)___(\d+)").astype(float)
    table["seconds"] = parts[0] * 3600 + parts[1] * 60 + parts[2]
    table["frame"] = parts[3]
    second = pd.read_csv(data / "labels" / "labels2.csv").dropna(subset=["imagePath"])
    second = second[second["imagePath"].str.endswith(".jpg")]
    second = pd.DataFrame(
        {
            "Filenames": second["imagePath"],
            "ov2": second["labels"].map(lambda s: second_grade(s, "OV")),
            "vm2": second["labels"].map(lambda s: second_grade(s, "VM")),
        }
    )
    return table.merge(second, on="Filenames", how="left")


def statistics(path: Path) -> dict[str, float]:
    """Size, colour, intensity, sharpness and entropy statistics of one frame."""
    image = Image.open(path)
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    hsv = np.asarray(image.convert("HSV"), dtype=np.float32) / 255
    grey = rgb.mean(2)
    lap = 4 * grey[1:-1, 1:-1] - grey[:-2, 1:-1] - grey[2:, 1:-1] - grey[1:-1, :-2] - grey[1:-1, 2:]
    hist = np.histogram(grey, bins=64, range=(0, 1))[0] + 1e-9
    hist = hist / hist.sum()
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return {
        "width": image.width,
        "height": image.height,
        "bytes": path.stat().st_size,
        "r": r.mean(),
        "g": g.mean(),
        "b": b.mean(),
        "r_std": r.std(),
        "g_std": g.std(),
        "b_std": b.std(),
        "hue": hsv[..., 0].mean(),
        "sat": hsv[..., 1].mean(),
        "val": hsv[..., 2].mean(),
        "dark": (grey < 0.1).mean(),
        "bright": (grey > 0.9).mean(),
        "g_over_r": g.mean() / max(r.mean(), 1e-6),
        "yellow": ((r > 0.4) & (g > 0.35) & (b < 0.25)).mean(),
        "sharp": lap.var(),
        "entropy": float(-(hist * np.log(hist)).sum()),
    }


def kappa(truth: pd.Series, predicted: pd.Series | np.ndarray) -> float:
    """Quadratic weighted kappa, the primary metric of the ordinal tasks."""
    return float(cohen_kappa_score(truth, predicted, weights="quadratic"))


def partition(split: dict[str, list[str]], *parts: str) -> set[str]:
    """File names of the samples in the given partitions of a split file."""
    return {Path(sample).name + ".jpg" for part in parts for sample in split[part]}


def features(frames: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Feature matrix of the frames, with `is_df` marking the `DF` file name source."""
    frames = frames.assign(is_df=(frames["source"] == "DF").astype(float))
    return frames[columns].to_numpy(dtype=float)


def main() -> None:
    """Measure what predicts the grades and write the report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", type=Path, help="the Dataset folder of the AI-KODA archive")
    parser.add_argument("--splits", type=Path, default=SPLITS)
    parser.add_argument("--report", type=Path, default=Path("aikoda_report.txt"))
    args = parser.parse_args()

    table = read_labels(args.data)
    stats = pd.DataFrame([statistics(args.data / "images" / n) for n in table["Filenames"]])
    table = pd.concat([table.reset_index(drop=True), stats], axis=1)
    lines: list[str] = []

    def say(text: str = "") -> None:
        print(text)
        lines.append(text)

    say(f"frames {len(table)}, patients {table['patient'].nunique()}")
    say("\n== grades by file name source")
    for target in ("ov", "vm"):
        say(pd.crosstab(table["source"], table[target]).to_string())
    say("\n== image sizes by source")
    say(table.groupby("source")[["width", "height", "bytes"]].describe().T.to_string())

    sets = {
        "source only": ["is_df"],
        "size and bytes": ["width", "height", "bytes"],
        "mean colour": COLOUR,
        "colour stats": COLOUR_SPREAD,
        "all statistics": list(stats.columns),
        "all statistics + source": [*stats.columns, "is_df"],
        "position in video": ["seconds", "frame"],
    }
    for task in ("ov", "vm"):
        split = json.loads((args.splits / f"ai-koda-{task}.json").read_text())
        train = table[table["Filenames"].isin(partition(split, "train", "val"))]
        test = table[table["Filenames"].isin(partition(split, "test"))]
        say(f"\n== {task.upper()} test {len(test)} frames, train and val {len(train)}")
        rated = test[test[f"{task}2"] >= 0]
        if len(rated):
            agreement = kappa(rated[task], rated[f"{task}2"])
            say(f"labels2.csv against labels1.csv on test: quadratic kappa {agreement:.3f}")
        for name, columns in sets.items():
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
            model.fit(features(train, columns), train[task])
            predicted = model.predict(features(test, columns))
            say(f"  {name:28s} quadratic kappa {kappa(test[task], predicted):.3f}")
        for source, part in test.groupby("source"):
            mean, std = part[task].mean(), part[task].std()
            say(f"  {source!s:9s} {len(part):4d} test frames, grade mean {mean:.2f}, std {std:.2f}")
    args.report.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
