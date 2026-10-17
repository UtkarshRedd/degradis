"""A minimal corruption type for the Degradis taxonomy registry (copy-me template).

The generator (``docrobust.corruptions``) applies anything registered through
``docrobust.corruptions.base.register`` that subclasses ``base.Corruption``:

    spec:  CorruptionSpec(name, family, description, provisional=True)
    apply(image, severity, rng) -> image     # the single required method

Image contract (base.py module docstring): RGB uint8 ``(H, W, 3)`` in and out,
same shape (``apply_corruption`` raises on any other geometry); ``severity`` is
an int in ``1..N_SEVERITIES`` (4), never 0; randomness only through the passed
``np.random.Generator`` (or the globally seeded ``random`` / ``np.random``), so
that the per-image seed SHA-256(dataset|image_id|corruption|severity) regenerates
the same pixels on any machine.

Registration: the family modules call ``base.register(MyType())`` at import time
and are imported by ``docrobust/corruptions/__init__.py``. The taxonomy gate
(``tests/test_taxonomy.py``) asserts that the registry equals
``configs/taxonomy.yaml`` exactly, pins the 12-core / 13-total counts and the
taxonomy version, and refuses provisional types, so a permanent addition edits
the module, the YAML and those pins together. ``provisional`` stays True until
the type has passed the calibration gate.

Calibration (README, *Adding a corruption type*): a type enters the core grid
only with its own held-out-dCER ladder. This template needs no OCR engine and
no GPU; it checks the contract, determinism and a descriptive SSIM ladder on a
synthetic page. The real ladder is::

    python scripts/run_calibration.py --types toy_stripes    # docTR, ~35 min

followed by the trend recipe in ``docs/calibration/CALIBRATION_REPORT.md``
(``docrobust.eval.bootstrap.severity_trend`` + ``holm_correction``) and the
visual-QA strips (``scripts/make_strips.py``).

``ToyStripes`` below is a PROTOCOL DEMONSTRATION, not a corruption anyone
should benchmark: it darkens a few horizontal bands whose count grows with
severity, at positions drawn from the passed rng. Registration happens inside
``main()`` on purpose, so importing this module never touches the registry.
"""

from __future__ import annotations

import numpy as np

from docrobust.corruptions import base


class ToyStripes(base.Corruption):
    """Darkened horizontal bands, 2 x severity of them, positions from ``rng``."""

    spec = base.CorruptionSpec(
        "toy_stripes", "photometric", "toy: darkened horizontal bands (demo only)"
    )  # provisional=True (the default) until a calibration ladder passes

    def apply(self, image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
        out = image.astype(np.float32)
        height = image.shape[0]
        band = max(1, height // 100)
        for _ in range(2 * severity):
            y = int(rng.integers(0, max(1, height - band)))
            out[y : y + band] *= 0.6
        return np.clip(out, 0, 255).astype(np.uint8)  # same shape, uint8: the contract


def main() -> int:
    from docrobust.calibration.covariates import ssim_to_clean
    from docrobust.viz.qa_grid import synthetic_text_page

    base.register(ToyStripes())
    print(
        f"[registry] {len(base.names())} names, {len(base.core_names())} core, in this process; "
        "the taxonomy gate would fail until configs/taxonomy.yaml lists toy_stripes"
    )

    page = synthetic_text_page(seed=0)
    previous = 1.0
    for severity in range(1, base.N_SEVERITIES + 1):
        first = base.apply_corruption(page, "toy_stripes", severity, dataset="demo", image_id="page0")
        again = base.apply_corruption(page, "toy_stripes", severity, dataset="demo", image_id="page0")
        assert first.shape == page.shape and first.dtype == np.uint8, "image contract"
        assert base.pixel_checksum(first) == base.pixel_checksum(again), "determinism"
        assert not np.array_equal(first, page), "a corruption must not be a no-op"
        ssim = ssim_to_clean(page, first)
        trend = "monotone" if ssim <= previous else "NOT monotone"
        print(f"[verified] s{severity}: checksum {base.pixel_checksum(first)[:12]}  ssim {ssim:.4f}  {trend}")
        previous = ssim

    print(
        "[next] permanent addition: register in a family module imported by docrobust.corruptions; "
        "list the name in configs/taxonomy.yaml; update the pins in tests/test_taxonomy.py; "
        "run scripts/run_calibration.py --types toy_stripes and the CALIBRATION_REPORT.md recipe; "
        "then provisional=False, one row in docs/calibration/type_severity_dcer.csv, "
        "band_table.csv recomputed, taxonomy version bumped, shards via "
        "scripts/build_shards.py --corruptions toy_stripes --jpeg-quality 85, docrobust-verify."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
