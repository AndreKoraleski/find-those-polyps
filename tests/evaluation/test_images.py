from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from find_those_polyps.evaluation.images import (
    CONTRASTS,
    budget_gains,
    budget_order,
    consistency,
    difficulty,
    error_consistency,
    gains,
    outcomes,
    rasch,
    strip,
)
from find_those_polyps.evaluation.ratings import (
    Measured,
    Setting,
    load_settings,
    save_settings,
)
from find_those_polyps.tasks.schema import TaskKind, TaskSpec

MODELS = [
    "random-resnet50",
    "imagenet-resnet50",
    "imagenet-dino-resnet50",
    "gastronet-resnet50-448",
]


def _setting(wrong: np.ndarray, points: list[float], draws: np.ndarray) -> Setting:
    n = wrong.shape[1]
    return Setting(
        task="cls/toy",
        protocol="linear",
        kind=TaskKind.CLASSIFICATION,
        n_classes=3,
        primary="mcc",
        n=n,
        models=MODELS,
        pretrained=np.array([False, True, True, True]),
        metrics={"mcc": Measured(np.array(points), draws, np.array(points)[:, None])},
        wrong=wrong,
        sample_ids=tuple(f"img{i}" for i in range(n)),
    )


def _toy(seed: int = 0) -> Setting:
    rng = np.random.default_rng(seed)
    n = 200
    ability = np.array([-1.0, 1.0, 0.5, 1.5])
    hardness = rng.normal(0, 1.5, n)
    right = rng.random((4, n)) < 1 / (1 + np.exp(-(ability[:, None] - hardness[None, :])))
    right[:, :5] = False
    points = [0.1, 0.6, 0.5, 0.7]
    draws = np.array(points)[:, None] + rng.normal(0, 0.01, (4, 500))
    return _setting(~right, points, draws)


def test_strip_removes_the_input_size_alone() -> None:
    assert strip("gastronet-resnet50-448") == "gastronet-resnet50"
    assert strip("imagenet-deit3-vitb16") == "imagenet-deit3-vitb16"
    assert strip("dinov2-vitb14-392") == "dinov2-vitb14"


def test_error_consistency_is_one_for_identical_errors_and_near_zero_when_independent() -> None:
    rng = np.random.default_rng(1)
    a = rng.random(20000) < 0.7
    assert error_consistency(a, a) == pytest.approx(1.0)
    b = rng.random(20000) < 0.7
    assert abs(error_consistency(a, b)) < 0.03
    assert error_consistency(~a, a) == pytest.approx(-0.42 / 0.58, abs=0.02)
    assert np.isnan(error_consistency(np.ones(5, bool), np.ones(5, bool)))


def test_rasch_orders_models_and_images() -> None:
    setting = _toy()
    right = outcomes(setting)
    assert right is not None
    ability, hardness = rasch(right)
    assert list(np.argsort(ability)) == [0, 2, 1, 3]
    assert hardness[:5].min() > np.median(hardness)


def test_difficulty_reports_shares_and_the_images_every_encoder_misses() -> None:
    summary, abilities, hardest = difficulty([_toy()])
    row = summary.iloc[0]
    assert row["missed_by_all"] >= 5 / 200
    assert 0 <= row["pretraining_only"] <= 1
    assert len(abilities) == 4
    assert {"img0", "img1", "img2", "img3", "img4"} <= set(hardest["sample_id"])


def test_gains_follow_the_contrasts_and_resolve_clear_differences() -> None:
    frame = gains([_toy()])
    labels = frame.set_index("contrast").loc["rn50 labels"]
    assert labels["gain"] == pytest.approx(0.5)
    assert labels["relative_gain"] == pytest.approx(0.25)
    assert bool(labels["resolved"])
    endoscopy = frame.set_index("contrast").loc["rn50 endoscopy dino"]
    assert endoscopy["other"] == "gastronet-resnet50-448"
    assert "vitb labels" not in set(frame["contrast"])


def test_gains_orient_losses() -> None:
    setting = _toy()
    setting.primary = "log_loss"
    setting.metrics = {"log_loss": setting.metrics["mcc"]}
    frame = gains([setting]).set_index("contrast")
    assert frame.loc["rn50 labels", "gain"] == pytest.approx(-0.5)


def test_consistency_reads_kappa_and_the_typical_pair() -> None:
    frame = consistency([_toy()])
    assert set(frame["measure"]) == {"kappa"}
    assert frame["typical"].notna().all()


def test_masked_settings_count_images_solved_from_the_per_image_metric() -> None:
    setting = _toy()
    values = np.array([[0.2, 0.6, 0.9], [0.7, 0.4, np.nan], [0.5, 0.5, 0.5], [0.1, 0.9, 0.3]])
    setting.wrong = None
    setting.n = 3
    setting.primary = "dice"
    setting.kind = TaskKind.SEGMENTATION
    setting.metrics = {"dice": Measured(np.zeros(4), np.zeros((4, 2)), np.zeros((4, 1)), values)}
    right = outcomes(setting)
    assert right is not None
    assert right.tolist()[1] == [True, False, False]
    assert set(consistency([setting])["measure"]) == {"correlation"}


def test_budget_gains_pair_the_224_pixel_encoders_at_every_budget() -> None:
    spec = TaskSpec.model_construct(id="cls/toy", kind=TaskKind.CLASSIFICATION, classes=["a", "b"])
    rows = []
    for model, full, few in (("random-resnet50", 0.1, 0.0), ("imagenet-resnet50", 0.5, 0.3)):
        for budget, score in (("full", full), ("shots:5", few)):
            rows.append(
                {
                    "task": "cls/toy",
                    "protocol": "linear",
                    "budget": budget,
                    "model": model,
                    "input_size": 224,
                    "score": score,
                    "primary_metric": "mcc",
                }
            )
    rows.append({**rows[-1], "model": "imagenet-resnet50-448", "input_size": 448, "score": 0.9})
    frame = budget_gains(pd.DataFrame(rows), {"cls/toy": spec}).set_index("budget")
    assert frame.loc["full", "relative_gain"] == pytest.approx(0.2)
    assert frame.loc["shots:5", "relative_gain"] == pytest.approx(0.15)


def test_settings_survive_saving(tmp_path: Path) -> None:
    setting = _toy()
    loaded = load_settings(save_settings([setting], tmp_path))[0]
    assert loaded.models == setting.models
    assert loaded.wrong is not None
    assert setting.wrong is not None
    assert np.array_equal(loaded.wrong, setting.wrong)
    assert loaded.sample_ids == setting.sample_ids


def test_every_contrast_pairs_two_distinct_encoders() -> None:
    assert all(c.base != c.other for c in CONTRASTS)
    assert len({c.name for c in CONTRASTS}) == len(CONTRASTS)


def test_budgets_sort_from_full_to_fewest_labels() -> None:
    budgets = ["shots:1", "n:10", "frac:0.01", "full", "shots:10", "n:100", "frac:0.1"]
    assert sorted(budgets, key=budget_order) == [
        "full",
        "frac:0.1",
        "frac:0.01",
        "n:100",
        "n:10",
        "shots:10",
        "shots:1",
    ]
