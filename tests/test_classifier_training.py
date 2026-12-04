from __future__ import annotations

import csv
from pathlib import Path

import pytest

from models.train_classifier import _load_dataset


@pytest.fixture
def dataset_csv(tmp_path: Path) -> Path:
    path = tmp_path / "data.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["text", "label", "language", "source_dataset"])
        writer.writerow(["totally fake claim here", "fake", "en", "a"])
        writer.writerow(["genuine news report", "real", "en", "b"])
        writer.writerow(["misleading", "misleading", "en", "c"])
        writer.writerow(["", "fake", "en", "d"])  # empty text -> dropped
    return path


def test_load_dataset_parses_and_maps_labels(dataset_csv: Path) -> None:
    texts, labels = _load_dataset(dataset_csv)
    assert texts == ["totally fake claim here", "genuine news report", "misleading"]
    assert labels == ["fake", "real", "fake"]


def test_load_dataset_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _load_dataset(tmp_path / "nope.csv")


def test_load_dataset_rejects_single_label(tmp_path: Path) -> None:
    path = tmp_path / "one_label.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["text", "label"])
        writer.writerow(["a", "fake"])
        writer.writerow(["b", "fake"])
    with pytest.raises(ValueError, match="both fake and real"):
        _load_dataset(path)
