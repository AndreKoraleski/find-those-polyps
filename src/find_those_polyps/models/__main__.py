"""Command line count of the parameters and operations of encoders built by factories.

Each encoder is named as for `polyps-evaluate`, `module:factory` or `path/to/file.py:factory`, built
on the CPU and measured at its input size, and its row replaces any earlier row of the same model in
the cost file, `results/costs.csv` by default. The leaderboard summary lists these costs next to the
pretraining data of every model.
"""

import argparse
from pathlib import Path

from find_those_polyps.evaluation.__main__ import EncoderReferenceError, load_encoder
from find_those_polyps.logging import configure_logging
from find_those_polyps.models.cost import COSTS_FILE, measure, write_costs

COSTS = Path("results") / COSTS_FILE
"""Default cost file, beside the leaderboard."""


def parser() -> argparse.ArgumentParser:
    """Arguments of `polyps-cost`.

    Returns:
        The parser.
    """
    result = argparse.ArgumentParser(prog="polyps-cost", description=__doc__)
    result.add_argument("encoders", nargs="+", help="module:factory or file.py:factory")
    result.add_argument("--output", type=Path, default=COSTS, help=f"default {COSTS}")
    result.add_argument("--log-level", default="WARNING")
    return result


def main(argv: list[str] | None = None) -> int:
    """Measure the encoders, record their costs and print them.

    Args:
        argv: Command line arguments without the program name, `sys.argv[1:]` when `None`.

    Returns:
        0 once every encoder is recorded.

    Raises:
        SystemExit: If the arguments are invalid or an encoder cannot be loaded, with status 2.
    """
    command = parser()
    args = command.parse_args(argv)
    configure_logging(args.log_level)
    costs = []
    for reference in args.encoders:
        try:
            encoder = load_encoder(reference)
        except EncoderReferenceError as error:
            command.error(str(error))
        cost = measure(encoder)
        costs.append(cost)
        print(
            f"{cost.model}: {cost.parameters / 1e6:.1f} M parameters, "
            f"{cost.macs / 1e9:.2f} G multiply accumulates at {cost.input_size} pixels"
        )
    write_costs(costs, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
