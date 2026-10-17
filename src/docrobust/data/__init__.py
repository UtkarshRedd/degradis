"""Dataset registry (license tiers), deterministic loader, chunked shard builder."""

from docrobust.data.build import (
    BuildConfig,
    BuildResult,
    IncompleteBuildError,
    InsufficientDiskSpaceError,
    build_shard,
)
from docrobust.data.loader import (
    ChecksumMismatch,
    ManifestEntry,
    corrupt_page,
    verify_entries,
)
from docrobust.data.registry import (
    SUBSETS,
    TIERS,
    SubsetSpec,
    by_tier,
    eval_only_subsets,
    get_subset,
    loader_only_subsets,
    redistributable_subsets,
    subset_keys,
)

__all__ = [
    "SUBSETS",
    "TIERS",
    "BuildConfig",
    "BuildResult",
    "ChecksumMismatch",
    "IncompleteBuildError",
    "InsufficientDiskSpaceError",
    "ManifestEntry",
    "SubsetSpec",
    "build_shard",
    "by_tier",
    "corrupt_page",
    "eval_only_subsets",
    "get_subset",
    "loader_only_subsets",
    "redistributable_subsets",
    "subset_keys",
    "verify_entries",
]
