"""Running cost of an encoder, counted from the network itself rather than timed.

Timings depend on the machine, so the cost of running an encoder is given as its parameters and
the multiply accumulate operations of one forward pass on one image at its input size. Operations
are counted by the FLOP counter of PyTorch on the matrix products, convolutions and attention of
the forward pass, each multiply accumulate being two floating point operations. Normalizations,
activations and the resizing of the input are left out, as is customary. The costs of every model
are kept in a CSV file beside the leaderboard, one row per model, so that the summary can list
them next to the pretraining data.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from find_those_polyps.models.encoder import Encoder

COSTS_FILE = "costs.csv"
"""Name of the cost file, in the folder of the leaderboard."""

COLUMNS = ("model", "input_size", "parameters", "macs")
"""Columns of the cost file, in order."""


class Cost(BaseModel):
    """Parameters and operations of one encoder at its input size.

    Attributes:
        model: Name of the encoder, as on the leaderboard.
        input_size: Side in pixels of the square input.
        parameters: Number of parameters, trainable or not, of the weighted modules.
        macs: Multiply accumulate operations of one forward pass on one image.
    """

    model_config = ConfigDict(frozen=True)

    model: str
    input_size: PositiveInt
    parameters: NonNegativeInt
    macs: NonNegativeInt


def count_parameters(encoder: Encoder) -> int:
    """Number of parameters of an encoder, shared tensors counted once.

    Args:
        encoder: Encoder whose parameters are counted.

    Returns:
        The total number of scalar parameters.
    """
    unique = {id(parameter): parameter for parameter in encoder.parameters()}
    return sum(parameter.numel() for parameter in unique.values())


def count_macs(encoder: Encoder) -> int:
    """Multiply accumulate operations of one forward pass on one image.

    The input is a black image of the encoder input size, preprocessed as any image would be, so
    that the count follows the input size and the preprocessing of the encoder. Attention runs in
    its plain form of matrix products, since the counter does not see inside the fused kernels
    of the CPU.

    Args:
        encoder: Encoder whose forward pass is counted, on the CPU.

    Returns:
        Half the floating point operations counted by PyTorch.
    """
    image = np.zeros((encoder.image_size, encoder.image_size, 3), dtype=np.uint8)
    batch = encoder.preprocess(image).unsqueeze(0).to("cpu")
    counter = FlopCounterMode(display=False)
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH), counter:
        encoder(batch)
    return int(counter.get_total_flops()) // 2


def measure(encoder: Encoder) -> Cost:
    """Parameters and operations of an encoder at its input size.

    Args:
        encoder: Encoder to measure.

    Returns:
        Its cost, keyed by its name.
    """
    return Cost(
        model=encoder.name,
        input_size=encoder.image_size,
        parameters=count_parameters(encoder),
        macs=count_macs(encoder),
    )


def read_costs(path: Path) -> pd.DataFrame:
    """Cost table of a file, empty when the file does not exist.

    Args:
        path: CSV file of costs.

    Returns:
        A table with the columns of `COLUMNS`, one row per model.
    """
    if not path.exists():
        return pd.DataFrame(columns=list(COLUMNS))
    return pd.read_csv(path)[list(COLUMNS)]


def write_costs(costs: list[Cost], path: Path) -> pd.DataFrame:
    """Merge costs into a file, replacing earlier rows of the same models.

    The file is sorted by model and replaced atomically through a temporary file.

    Args:
        costs: Costs to record.
        path: CSV file of costs, created with its parent directories when missing.

    Returns:
        The merged table.
    """
    new = pd.DataFrame([cost.model_dump() for cost in costs], columns=list(COLUMNS))
    old = read_costs(path)
    merged = pd.concat([old[~old["model"].isin(new["model"])], new], ignore_index=True)
    merged = merged.sort_values("model", ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    merged.to_csv(temporary, index=False, lineterminator="\n")
    temporary.replace(path)
    return merged
