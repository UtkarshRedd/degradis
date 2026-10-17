"""Taxonomy gate: the code registry must match configs/taxonomy.yaml exactly,
and every registered corruption must honor the base.py image contract."""

import datetime
from pathlib import Path

import numpy as np
import pytest
import yaml

import docrobust.corruptions  # noqa: F401 — importing registers the full taxonomy
from docrobust.corruptions import base
from docrobust.viz.qa_grid import synthetic_text_page

TAXONOMY_PATH = Path(__file__).resolve().parents[1] / "configs" / "taxonomy.yaml"


def _taxonomy() -> dict:
    with open(TAXONOMY_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _expected_name_to_family() -> dict[str, str]:
    tax = _taxonomy()
    return {
        entry["name"]: family
        for family, entries in tax["families"].items()
        for entry in entries
    }


@pytest.fixture(scope="module")
def page() -> np.ndarray:
    # 320x240 (WxH) synthetic document page -> shape (240, 320, 3).
    return synthetic_text_page(width=320, height=240, seed=0)


class TestRegistryMatchesTaxonomy:
    def test_names_match_exactly(self) -> None:
        assert set(base.names()) == set(_expected_name_to_family())

    def test_count_12_core_plus_dim_scan(self) -> None:
        assert len(base.core_names()) == 12
        assert len(base.names()) == 13
        assert "dim_scan" not in base.core_names()
        assert base.get("dim_scan").spec.family == "compound"

    def test_families_match_exactly(self) -> None:
        expected = _expected_name_to_family()
        actual = {n: base.get(n).spec.family for n in base.names()}
        assert actual == expected

    def test_compound_family_is_only_dim_scan(self) -> None:
        compound = [c.spec.name for c in base.by_family("compound")]
        assert compound == ["dim_scan"]

    def test_severity_count_matches_yaml(self) -> None:
        assert _taxonomy()["severities"] == base.N_SEVERITIES

    def test_yaml_families_are_known(self) -> None:
        assert set(_taxonomy()["families"]) <= set(base.FAMILIES)

    def test_version_1_0_locked(self) -> None:
        # Severity-parameter lock (docs/calibration/CALIBRATION_REPORT.md §8):
        # taxonomy v1.0 is frozen; parameter changes require a version bump.
        tax = _taxonomy()
        assert tax["version"] == "1.0"
        assert tax["locked"] == datetime.date(2026, 7, 2)

    def test_no_spec_is_provisional(self) -> None:
        # All v1.0 types passed the calibration gate; provisional=True is
        # reserved for future, not-yet-calibrated additions.
        provisional = [n for n in base.names() if base.get(n).spec.provisional]
        assert provisional == []


@pytest.mark.parametrize("name", sorted(_expected_name_to_family()))
@pytest.mark.parametrize("severity", [1, base.N_SEVERITIES])
def test_apply_contract(name: str, severity: int, page: np.ndarray) -> None:
    out = base.apply_corruption(
        page, name, severity, dataset="taxonomy_gate", image_id="page0"
    )
    assert out.shape == page.shape
    assert out.dtype == np.uint8
    assert out is not page
