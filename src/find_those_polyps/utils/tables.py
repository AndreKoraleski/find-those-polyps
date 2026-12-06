"""Atomic writing of the CSV tables of results."""

from pathlib import Path

import pandas as pd


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write a table without its index and with Unix line endings, replacing the file atomically.

    The table goes to a temporary file beside `path`, which then replaces it, so that a reader never
    sees a partly written file. Missing parent directories are created.

    Args:
        frame: Table to write.
        path: Destination CSV file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False, lineterminator="\n")
    temporary.replace(path)
