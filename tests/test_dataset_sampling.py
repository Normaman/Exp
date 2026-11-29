from collections import Counter

import pytest

from utils.dataset_utils import (
    split_sample_ids,
    task_sampling_probabilities,
    validation_group_key,
)


REDUCED_COUNTS = Counter(
    {
        0: 1000,
        1: 1000,
        2: 1000,
        3: 200,
        4: 1624,
        5: 440,
        6: 485,
    }
)


def test_original_profile_matches_complete_adair_task_mix():
    probabilities = task_sampling_probabilities(REDUCED_COUNTS, "original_profile")

    assert sum(probabilities.values()) == pytest.approx(1.0)
    assert sum(probabilities[index] for index in (0, 1, 2)) == pytest.approx(
        46296 / 106907
    )
    assert probabilities[3] == pytest.approx(24000 / 106907)
    assert probabilities[4] == pytest.approx(16396 / 106907)
    assert probabilities[5] == pytest.approx(10515 / 106907)
    assert probabilities[6] == pytest.approx(9700 / 106907)


def test_original_profile_is_independent_of_reduction_ratio():
    first = task_sampling_probabilities(REDUCED_COUNTS, "original_profile")
    uneven_reduction = Counter({0: 10, 1: 50, 2: 200, 3: 3, 4: 700, 5: 9, 6: 1})
    second = task_sampling_probabilities(uneven_reduction, "original_profile")

    assert second == pytest.approx(first)


def test_uniform_task_profile_respects_active_subset():
    probabilities = task_sampling_probabilities(Counter({0: 1000, 3: 2}), "uniform_task")

    assert probabilities == {0: 0.5, 3: 0.5}


def test_uniform_restoration_balances_five_families():
    probabilities = task_sampling_probabilities(REDUCED_COUNTS, "uniform_restoration")

    assert sum(probabilities[index] for index in (0, 1, 2)) == pytest.approx(0.2)
    assert probabilities[0] == pytest.approx(1 / 15)
    assert probabilities[1] == pytest.approx(1 / 15)
    assert probabilities[2] == pytest.approx(1 / 15)
    for index in (3, 4, 5, 6):
        assert probabilities[index] == pytest.approx(0.2)


def test_uniform_restoration_rebalances_active_families():
    probabilities = task_sampling_probabilities(
        Counter({0: 10, 1: 10, 3: 5, 5: 1}), "uniform_restoration"
    )

    assert probabilities == pytest.approx({0: 1 / 6, 1: 1 / 6, 3: 1 / 3, 5: 1 / 3})


def test_rain_focused_assigns_40_percent_to_rain():
    probabilities = task_sampling_probabilities(REDUCED_COUNTS, "rain_focused")
    original = task_sampling_probabilities(REDUCED_COUNTS, "original_profile")

    assert probabilities[3] == pytest.approx(0.4)
    assert sum(probabilities.values()) == pytest.approx(1.0)
    # Non-rain tasks keep their original relative proportions.
    assert probabilities[0] / probabilities[4] == pytest.approx(
        original[0] / original[4]
    )


def test_rain_focused_falls_back_for_an_active_subset_without_rain():
    counts = Counter({0: 20, 4: 10})

    assert task_sampling_probabilities(counts, "rain_focused") == pytest.approx(
        task_sampling_probabilities(counts, "original_profile")
    )


def test_weak_restoration_balances_three_weak_families():
    probabilities = task_sampling_probabilities(REDUCED_COUNTS, "weak_restoration")

    assert sum(probabilities[index] for index in (0, 1, 2)) == pytest.approx(1 / 3)
    assert probabilities[3] == pytest.approx(1 / 3)
    assert probabilities[5] == pytest.approx(1 / 3)
    assert probabilities[4] == 0
    assert probabilities[6] == 0


def test_scene_grouped_validation_split_is_disjoint_and_keeps_noise_pairs_together():
    samples = []
    for task in (0, 1, 2):
        for name in ("a.png", "b.png", "c.png", "d.png"):
            samples.append({"clean_id": f"/denoise/{name}", "de_type": task})
    samples.extend(
        [
            {"clean_id": "/haze/0001_0.8.png", "de_type": 4},
            {"clean_id": "/haze/0001_0.9.png", "de_type": 4},
            {"clean_id": "/haze/0002_0.8.png", "de_type": 4},
        ]
    )
    train = split_sample_ids(samples, 0.25, 9, "train")
    validation = split_sample_ids(samples, 0.25, 9, "validation")

    train_keys = {(row["de_type"], validation_group_key(row)) for row in train}
    validation_keys = {
        (row["de_type"], validation_group_key(row)) for row in validation
    }
    assert train_keys.isdisjoint(validation_keys)
    validation_noise_names = {
        validation_group_key(row) for row in validation if row["de_type"] < 3
    }
    for name in validation_noise_names:
        assert {
            row["de_type"]
            for row in validation
            if validation_group_key(row) == name and row["de_type"] < 3
        } == {0, 1, 2}
