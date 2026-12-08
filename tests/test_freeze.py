"""Independent corruption cases for saved partition invariants."""

from copy import deepcopy

import pytest

from analysis.freeze import validate_folds


def partitions():
    return [{"fold": 1, "train": [4, 5, 6, 7], "validation": [0, 1, 2, 3]},
            {"fold": 2, "train": [0, 1, 2, 3], "validation": [4, 5, 6, 7]}]


def test_saved_partitions_cover_each_row_once_with_group_isolation():
    assert validate_folds(partitions(), ["a", "a", "b", "b", "c", "c", "d", "d"],
                          [0, 1]*4)["validation_exactly_once"]


def test_corrupt_saved_assignment_is_rejected():
    folds = partitions()
    folds[0]["validation"] = [0, 1, 2, 2]
    with pytest.raises(ValueError, match="Duplicate"):
        validate_folds(folds, ["a", "a", "b", "b", "c", "c", "d", "d"], [0, 1]*4)
    folds = partitions()
    folds[0]["validation"][-1] = 99
    with pytest.raises(ValueError, match="out-of-range"):
        validate_folds(folds, list("aabbccdd"), [0, 1]*4)


def test_row_disjointness_does_not_imply_account_disjointness():
    with pytest.raises(ValueError, match="account overlap"):
        validate_folds(partitions(), list("aabbacdd"), [0, 1]*4)


def test_class_support_and_validation_multiplicity_are_required():
    with pytest.raises(ValueError, match="both-class"):
        validate_folds(partitions(), list("aabbccdd"), [0]*4+[0, 1, 0, 1])
    repeated = [deepcopy(partitions()[0]), deepcopy(partitions()[0])]
    with pytest.raises(ValueError, match="exactly once"):
        validate_folds(repeated, list("aabbccdd"), [0, 1]*4)
