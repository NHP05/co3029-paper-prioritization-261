"""Byte-level contract for the supplied Session 20 UTF-8 dataset."""
from hashlib import sha256
from pathlib import Path


def assert_raw_snapshot(root: Path) -> None:
    expected = {
        "train.csv": "d591c126e1a7554895a72749f04ea95be199526d1b05ebe42803783d8be4822a",
        "Test.csv": "6114a9cad2c614daaadbcc857008266d290ce10450ac352f12aa8641e05d0c6c",
        "Submission.csv": "88a1d0ff0b3b00b8a380fe87d1b353e6cdf2045ef06a571c1149e2ffb8e38816",
    }
    actual = {
        f.name: sha256(f.read_bytes()).hexdigest()
        for f in (root / "data" / "raw").iterdir() if f.is_file()
    }
    assert actual == expected
