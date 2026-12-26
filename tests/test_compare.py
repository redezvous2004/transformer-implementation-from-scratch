"""The paired bootstrap of scripts/compare.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare import bootstrap  # noqa: E402

REFERENCE = ["the cat sat on the mat", "a dog ran in the park", "we like green tea", "it rains a lot here"] * 10


def test_same_translations_differ_by_nothing():
    result = bootstrap(REFERENCE, REFERENCE, REFERENCE, draws=50)
    assert result["difference"] == 0 and result["interval_95"] == [0, 0] and result["first"] == 100


def test_better_translations_get_an_interval_above_zero():
    worse = [" ".join(line.split()[:3]) for line in REFERENCE]
    result = bootstrap(REFERENCE, worse, REFERENCE, draws=200)
    assert result["difference"] > 0 and result["interval_95"][0] > 0
