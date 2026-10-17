"""Control conditions: the shard path with no corruption (not part of the taxonomy).

``clean_jpeg`` returns the clean page unchanged. A shard built for it
(build_shard, JPEG q85 on the pods) therefore holds the clean page after
exactly the storage round trip every corrupted cell takes: corrupt_page ->
JPEG encode at the build quality -> manifest (seed, pixel checksum, file
sha256) -> sha256-verified decode on read. Scoring it next to the clean cell
(which reads the lossless corpus page) measures what that round trip alone
does to a retriever's score; dividing a corrupted cell's score by it gives
robustness with both sides stored the same way (the clean-JPEG control,
twenty-fourth note on PS-D.f in docs/paper/V1_1_PRESPEC.md).

Every severity is the identity; campaigns use severity 1 only
(``clean_jpeg:1``). Registered through base.register_control, so it never
appears in names(), core_names() or by_family() and configs/taxonomy.yaml is
unchanged.
"""

from __future__ import annotations

import numpy as np

from docrobust.corruptions import base


class CleanJpeg(base.Corruption):
    """Identity: the page itself (a copy); the shard encode supplies the JPEG step."""

    spec = base.CorruptionSpec(
        "clean_jpeg", base.CONTROL_FAMILY,
        "control: the clean page, stored and read through the shard path (JPEG encode + decode)",
        provisional=False)  # nothing to calibrate: identity at every severity

    def apply(self, image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
        return image.copy()


base.register_control(CleanJpeg())
