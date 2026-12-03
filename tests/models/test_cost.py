from pathlib import Path

import pandas as pd
import pytest
import torch
from torch import nn

from find_those_polyps.models import Encoder
from find_those_polyps.models.__main__ import main
from find_those_polyps.models.cost import (
    Cost,
    count_macs,
    count_parameters,
    measure,
    read_costs,
    write_costs,
)


class Tiny(Encoder):
    """A convolution then a linear layer sharing nothing, with known operation counts."""

    def __init__(self, image_size: int = 8) -> None:
        super().__init__()
        self.name = f"tiny-{image_size}"
        self.description = "Tiny network with known counts."
        self.image_size = image_size
        self.conv = nn.Conv2d(3, 4, kernel_size=1, bias=False)
        self.head = nn.Linear(4, 2)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features: torch.Tensor = self.head(self.conv(images).mean(dim=(2, 3)))
        return features

    def postprocess(self, output: torch.Tensor) -> torch.Tensor:
        return output


class Attending(Tiny):
    """Tiny network whose pixels attend to each other without weights."""

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        tokens = self.conv(images).flatten(2).transpose(1, 2).unsqueeze(1).contiguous()
        mixed = nn.functional.scaled_dot_product_attention(tokens, tokens, tokens)
        features: torch.Tensor = self.head(mixed.mean(dim=(1, 2)))
        return features


def build() -> Tiny:
    return Tiny(16)


def test_counts_follow_the_layers_and_the_input_size() -> None:
    small, large = Tiny(8), Tiny(16)
    assert count_parameters(small) == 3 * 4 + 4 * 2 + 2
    assert count_macs(small) == 8 * 8 * 3 * 4 + 4 * 2
    assert count_macs(large) == 16 * 16 * 3 * 4 + 4 * 2
    assert measure(large) == Cost(model="tiny-16", input_size=16, parameters=22, macs=3080)


def test_attention_is_counted_in_full() -> None:
    tokens = 8 * 8
    assert count_macs(Attending(8)) == tokens * 3 * 4 + 2 * tokens * tokens * 4 + 4 * 2


def test_shared_parameters_are_counted_once() -> None:
    encoder = Tiny()
    encoder.copy = encoder.head
    assert count_parameters(encoder) == 22


def test_costs_merge_into_the_file_by_model(tmp_path: Path) -> None:
    path = tmp_path / "costs.csv"
    assert read_costs(path).empty
    write_costs([Cost(model="b", input_size=224, parameters=2, macs=3)], path)
    write_costs(
        [
            Cost(model="a", input_size=224, parameters=1, macs=1),
            Cost(model="b", input_size=448, parameters=2, macs=12),
        ],
        path,
    )
    frame = pd.read_csv(path)
    assert frame.values.tolist() == [["a", 224, 1, 1], ["b", 448, 2, 12]]


def test_command_records_encoders_built_by_factories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    output = tmp_path / "costs.csv"
    assert main(["tests.models.test_cost:build", "--output", str(output)]) == 0
    assert read_costs(output).values.tolist() == [["tiny-16", 16, 22, 3080]]
    assert "tiny-16: 0.0 M parameters" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["tests.models.test_cost:missing", "--output", str(output)])
