"""Feature extraction with a frozen encoder."""

from collections import deque
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Self

import numpy as np
import torch
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from tqdm.auto import tqdm

from find_those_polyps.evaluation.store import FeatureStore
from find_those_polyps.models.encoder import Encoder, encode
from find_those_polyps.tasks.schema import Sample, Target


class Features(BaseModel):
    """Frozen representations of one partition with the corresponding targets.

    Attributes:
        values: Features on the CPU, of shape (N, D) for global features in float32 or
            (N, D, h, w) for dense features in float16.
        targets: Target of each sample, a class index, an indicator vector, a mask or a table of
            boxes depending on the task kind.
        ids: Sample identifiers in the order of `values`, empty when unknown.
        paths: Canonical image paths relative to the data root in the order of `values`, empty
            when unknown.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    values: torch.Tensor
    targets: tuple[Target, ...]
    ids: tuple[str, ...] = ()
    paths: tuple[str, ...] = ()

    def subset(self, indices: NDArray[np.intp]) -> Self:
        """Samples at the given positions, in the given order.

        Identifiers and paths are indexed like the values, so they must be filled for a nonempty
        selection.

        Args:
            indices: Positions into the partition, possibly repeated.

        Returns:
            A copy holding the selected values, targets, identifiers and paths.
        """
        index = torch.as_tensor(indices, dtype=torch.long)
        return self.model_copy(
            update={
                "values": self.values[index],
                "targets": tuple(self.targets[i] for i in indices),
                "ids": tuple(self.ids[i] for i in indices),
                "paths": tuple(self.paths[i] for i in indices),
            }
        )

    def labels(self) -> NDArray[np.int64]:
        """Class indices of single label targets.

        Returns:
            An integer array of shape (N,).
        """
        return np.asarray(self.targets, dtype=np.int64)

    def indicators(self, n_classes: int) -> NDArray[np.float64]:
        """Targets as an indicator matrix.

        Indicator vectors are stacked as they are and class indices are one hot encoded.

        Args:
            n_classes: Number of classes C.

        Returns:
            A float array of shape (N, C).
        """
        if self.targets and isinstance(self.targets[0], np.ndarray):
            return np.stack([np.asarray(t, dtype=np.float64) for t in self.targets])
        return np.eye(n_classes)[self.labels()]


def extract(
    encoder: Encoder,
    samples: Sequence[Sample],
    *,
    dense: bool,
    batch_size: int,
    device: torch.device,
    description: str = "",
    store: FeatureStore | None = None,
    workers: int = 0,
    prefetch: int = 2,
) -> Features:
    """Encode every sample, keeping global features in float32 and dense maps in float16.

    Samples may arrive in any order, and the result follows `samples.ids` when the sequence
    provides it, so that partitions keep their canonical order. Images whose features are in
    `store` are not encoded again, and fresh features are added to it. The encoder is put in
    evaluation mode and moved to `device`.

    Args:
        encoder: Frozen encoder applied to the images.
        samples: Samples of one partition, read once in iteration order.
        dense: Whether to extract dense feature maps instead of global embeddings.
        batch_size: Number of images encoded together.
        device: Device on which the encoder runs.
        description: Label of the progress bar.
        store: Features already encoded, read and extended in place when given.
        workers: Threads preprocessing images ahead of the device, none by default, as in
            `extract_many`.
        prefetch: Batches prepared ahead of the one being encoded when `workers` is positive.

    Returns:
        The features on the CPU with the targets, identifiers and paths of the samples.

    Raises:
        ValueError: If the encoder produces features of an unexpected shape.
    """
    (features,) = extract_many(
        [encoder],
        samples,
        dense=dense,
        batch_size=batch_size,
        device=device,
        description=description,
        stores=[store],
        workers=workers,
        prefetch=prefetch,
    )
    return features


@torch.inference_mode()
def extract_many(
    encoders: Sequence[Encoder],
    samples: Sequence[Sample],
    *,
    dense: bool,
    batch_size: int,
    device: torch.device,
    description: str = "",
    stores: Sequence[FeatureStore | None] | None = None,
    workers: int = 0,
    prefetch: int = 2,
) -> list[Features]:
    """Encode every sample with several encoders, reading and decoding each image once.

    Every image is handed to each encoder whose store lacks its features, and each encoder runs
    on its own batches, so that a streamed dataset is downloaded once for all of them. All
    encoders are put in evaluation mode and moved to `device` together. Ordering and precision
    follow `extract`.

    With positive `workers`, a pool of that many threads runs `preprocess` on the images of up to
    `prefetch` batches beyond the one being encoded, so that the host prepares later batches while
    the device computes. Batches hold the same images in the same order either way, so the
    features are identical, and only the overlap between host and device changes. Encoders with
    equal `preprocess_key` preprocess each image once between them, which gives them the same
    tensor they would compute apart.

    Args:
        encoders: Frozen encoders applied to the images.
        samples: Samples of one partition, read once in iteration order.
        dense: Whether to extract dense feature maps instead of global embeddings.
        batch_size: Number of images encoded together by each encoder.
        device: Device on which the encoders run.
        description: Label of the progress bar.
        stores: Features already encoded by each encoder, read and extended in place, or `None`
            to store nothing.
        workers: Threads preprocessing images ahead of the device, zero to preprocess each batch
            when it is encoded.
        prefetch: Batches of each encoder prepared ahead of the one being encoded when `workers`
            is positive.

    Returns:
        The features of each encoder in the order of `encoders`, on the CPU, with the targets,
        identifiers and paths of the samples.

    Raises:
        ValueError: If an encoder produces features of an unexpected shape, or if the number of
            stores differs from the number of encoders.
    """
    stores = [None] * len(encoders) if stores is None else list(stores)
    if len(stores) != len(encoders):
        raise ValueError(f"{len(encoders)} encoders but {len(stores)} stores")
    for encoder in encoders:
        encoder.eval().to(device)
    rows: list[list[torch.Tensor | None]] = [[] for _ in encoders]
    inputs: list[list[Future[torch.Tensor] | torch.Tensor]] = [[] for _ in encoders]
    waiting: list[list[int]] = [[] for _ in encoders]
    ready: list[deque[tuple[list[Future[torch.Tensor] | torch.Tensor], list[int]]]] = [
        deque() for _ in encoders
    ]
    targets: list[Target] = []
    ids: list[str] = []
    paths: list[str] = []
    pool = ThreadPoolExecutor(workers) if workers > 0 else None
    ahead = prefetch if pool is not None else 0
    keys = [encoder.preprocess_key() for encoder in encoders]

    def prepare(index: int, image: NDArray[np.uint8]) -> Future[torch.Tensor] | torch.Tensor:
        """Preprocessed image for one encoder, or its pending preprocessing in the pool."""
        if pool is None:
            return encoders[index].preprocess(image)
        return pool.submit(encoders[index].preprocess, image)

    def close(index: int) -> None:
        """Queue the images gathered for one encoder as a batch."""
        if inputs[index]:
            ready[index].append((inputs[index], waiting[index]))
            inputs[index], waiting[index] = [], []

    def flush(index: int) -> None:
        """Encode the oldest queued batch of one encoder, place its rows and store them."""
        items, positions = ready[index].popleft()
        tensors = [item.result() if isinstance(item, Future) else item for item in items]
        output = encode(encoders[index], tensors, device, dense=dense).detach().float().cpu()
        output = output.half() if dense else output
        for position, row in zip(positions, output, strict=True):
            rows[index][position] = row
        store = stores[index]
        if store is not None:
            store.put([paths[position] for position in positions], output, dense)

    try:
        for sample in tqdm(samples, desc=description, leave=False):
            targets.append(sample.target)
            ids.append(sample.id)
            paths.append(sample.path)
            prepared: dict[tuple[object, ...], Future[torch.Tensor] | torch.Tensor] = {}
            for index, store in enumerate(stores):
                cached = store.get(sample.path, dense) if store is not None else None
                rows[index].append(cached)
                if cached is None:
                    key = keys[index]
                    item = prepared.get(key) if key is not None else None
                    if item is None:
                        item = prepare(index, sample.image)
                        if key is not None:
                            prepared[key] = item
                    inputs[index].append(item)
                    waiting[index].append(len(ids) - 1)
                    if len(inputs[index]) == batch_size:
                        close(index)
                        while len(ready[index]) > ahead:
                            flush(index)
        for index in range(len(encoders)):
            close(index)
            while ready[index]:
                flush(index)
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    canonical = getattr(samples, "ids", None)
    order = None
    if canonical is not None and list(canonical) != ids:
        position = {sample_id: i for i, sample_id in enumerate(ids)}
        order = [position[sample_id] for sample_id in canonical]
        targets = [targets[i] for i in order]
        ids = [ids[i] for i in order]
        paths = [paths[i] for i in order]
    results = []
    for encoded in rows:
        values = torch.stack([row for row in encoded if row is not None])
        if order is not None:
            values = values[torch.as_tensor(order, dtype=torch.long)]
        results.append(
            Features(values=values, targets=tuple(targets), ids=tuple(ids), paths=tuple(paths))
        )
    return results
