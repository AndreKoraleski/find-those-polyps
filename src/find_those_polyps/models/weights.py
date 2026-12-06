"""Conversion of released checkpoints into the plain tensors the team encoders load."""

from collections.abc import Callable, Sequence
from pathlib import Path

import torch
from safetensors.torch import save_file


def save_converted(argv: Sequence[str], convert: Callable[[Path], dict[str, torch.Tensor]]) -> None:
    """Convert a release checkpoint and save its tensors in the safetensors format.

    It is the command line of every team encoder whose release needs converting, and it creates the
    parent directories of the converted file.

    Args:
        argv: Path of the release checkpoint, then path of the converted weights.
        convert: Function mapping the path of a release checkpoint to plain tensors.
    """
    source, target = Path(argv[0]), Path(argv[1])
    target.parent.mkdir(parents=True, exist_ok=True)
    save_file(convert(source), target)
    print(f"converted {source} to {target}")
