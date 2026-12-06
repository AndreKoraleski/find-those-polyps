"""Smoke test of `polyps-pretrain` on the units already cached, never for results.

The real runs wait for the whole corpus. Here the corpus card is restricted to the units with a
cache marker under ROOT, so a short run can start while the rest still downloads.

Usage: python smoke_pretrain.py ROOT [polyps-pretrain arguments]
"""

import sys
from pathlib import Path

from find_those_polyps.pretraining import train
from find_those_polyps.pretraining.corpora import CorpusCard

_corpus = train.corpus


def _cached_only(key: str) -> CorpusCard:
    card = _corpus(key)
    marks = Path(sys.argv[1]) / "corpora" / key / ".complete"
    done = {path.stem for path in marks.glob("*.json")}
    return card.model_copy(update={"archives": tuple(a for a in card.archives if a.unit in done)})


train.corpus = _cached_only
sys.exit(train.main(sys.argv[2:]))
