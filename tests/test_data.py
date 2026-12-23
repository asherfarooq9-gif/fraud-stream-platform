import hashlib
from pathlib import Path

import pandas as pd
import pytest

from fraudstream import data


def test_time_split_never_puts_later_rows_in_an_earlier_part(card_frame: pd.DataFrame) -> None:
    parts = data.time_split(card_frame.sample(frac=1, random_state=1))

    assert parts.train["Time"].max() < parts.validation["Time"].min()
    assert parts.validation["Time"].max() < parts.test["Time"].min()
    assert len(parts.train) + len(parts.validation) + len(parts.test) == len(card_frame)


def test_time_split_keeps_rows_with_the_same_timestamp_together() -> None:
    frame = pd.DataFrame({"Time": [0.0] * 59 + [1.0] * 10 + [2.0] * 20 + [3.0] * 11})

    parts = data.time_split(frame)

    assert set(parts.train["Time"]).isdisjoint(parts.validation["Time"])
    assert set(parts.validation["Time"]).isdisjoint(parts.test["Time"])


def test_load_removes_exact_duplicates_and_sorts_by_time(
    card_frame: pd.DataFrame, tmp_path: Path
) -> None:
    path = tmp_path / "d.pq"
    pd.concat([card_frame, card_frame.head(7)]).sample(frac=1, random_state=2).to_parquet(path)

    loaded = data.load(path)

    assert len(loaded) == len(card_frame)
    assert loaded["Time"].is_monotonic_increasing


def test_load_rejects_a_file_with_missing_columns(card_frame: pd.DataFrame, tmp_path: Path) -> None:
    path = tmp_path / "d.pq"
    card_frame.drop(columns="V3").to_parquet(path)

    with pytest.raises(data.DataContractError, match="V3"):
        data.load(path)


def test_load_rejects_nulls(card_frame: pd.DataFrame, tmp_path: Path) -> None:
    path = tmp_path / "d.pq"
    card_frame.loc[5, "V1"] = None
    card_frame.to_parquet(path)

    with pytest.raises(data.DataContractError, match="null"):
        data.load(path)


def test_download_rejects_wrong_checksum_and_leaves_no_file(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"tampered")
    target = tmp_path / "out.pq"

    with pytest.raises(data.DataContractError, match="sha256"):
        data.download(target, url=source.as_uri(), sha256="0" * 64)

    assert not target.exists()


def test_download_keeps_verified_file_and_does_not_fetch_twice(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"good")
    digest = hashlib.sha256(b"good").hexdigest()
    target = tmp_path / "out.pq"
    data.download(target, url=source.as_uri(), sha256=digest)
    source.unlink()

    data.download(target, url=source.as_uri(), sha256=digest)

    assert target.read_bytes() == b"good"
