"""Model-matrix registry: aggregate MODEL_SPECS from the wrapper modules.

Matrix v2 (METHODS section 4.2, adopted 2026-07-02; Nemotron V2 swap +
appendix anchor 2026-07-08): 12 systems / 13 result rows plus the
``tomoro_colqwen3_8b`` appendix-anchor row. Each wrapper module exports a
module-level ``MODEL_SPECS: dict[str, dict]``
mapping a result-row key to a spec dict per the build convention:

    {
      "model_id":       HF checkpoint id (or a pipeline label for OCR rows),
      "wrapper":        Retriever class or factory callable,
      "embedding_type": "multi" | "single" | "dual" (dual requires "modes"),
      "revision":       pinned HF revision sha (None allowed for non-HF rows),
      "batch_default":  page-embedding batch size,
      "vram_note":      free text,
      "license_note":   free text,
      "env":            "default" (the single python environment; the
                        "nemo-legacy" value and its driver routing were
                        retired 2026-07-08 with the 1b-v1 row — see below),
      "modes":          optional list of mode names (jina-v4 dual readout),
      "grid":           optional "full" (default) | "reduced" = clean + 12 x
                        severities {2,4} = 25 conditions (METHODS section 4.3).
                        Matrix v2 policy: the two Surya OCR rows
                        (ocr_bm25_surya, ocr_dense_surya) are "reduced", as are
                        the appendix-anchor row tomoro_colqwen3_8b and
                        nemotron_colembed_3b_v2 (approved cost trim; 250-cell
                        store row);
                        ocr_bm25_tesseract STAYS "full" because it is the
                        retr-mCE normalizing denominator b, needed for every
                        grid cell of every system (METHODS section 2.2),
      "role":           optional tag ("appendix_anchor": reported in the
                        appendix, not a headline matrix system),
      "encode_group":   optional tag; rows sharing it run through the
                        runner's dual-write group API (runner.evaluate_group)
                        via scripts/run_matrix.py --encode-groups: ONE encode
                        pass per condition writes every member row's matrix.
                        The shared views come from the spec's optional
                        "group_loader" (callable or module-attribute name),
                        falling back to the module's load_<group_slug>_dual
                        convention (multi_vector_v2.load_jina_v4_dual),
    }

Aggregation is LAZY and DEFENSIVE: wrapper modules are imported on first use,
and every missing/broken module is collected into ONE error message (the
wrapper modules are built concurrently by separate agents; a partial tree must
fail with an actionable list, not the first ImportError). Wrapper modules are
contract-bound to keep heavy imports (torch, transformers, engines) lazy so
that importing them — and therefore aggregating specs — never needs a GPU
stack.

The Nemotron ColEmbed row lives in ``docrobust.retrieval.nemo_colembed``:
``nvidia/llama-nemotron-colembed-vl-3b-v2`` loads on the pinned modern stack
(transformers 5.12.1, trust_remote_code), so EVERY row now runs in the single
default environment. The retired ``nvidia/llama-nemoretriever-colembed-1b-v1``
row could not load with any attention backend on the modern stack
(results/pod_validation.json) and its ``env: "nemo-legacy"`` /
--python-override routing machinery was deleted 2026-07-08 (here and, pending
the driver owner's cleanup, in scripts/run_matrix.py); git history preserves
it.
"""

from __future__ import annotations

import importlib
import inspect
from typing import Any, Iterable, Mapping

# Supported environments. "nemo-legacy" was removed 2026-07-08 with the
# llama-nemoretriever-colembed-1b-v1 retirement; "legacy4x" was added
# 2026-07-09 for the 4.57-era remote-code rows (jina-v4 pair + tomoro): both
# checkpoints are BROKEN under the pinned transformers 5.12.1 (jina degrades
# silently - vision-side embedding collapse; tomoro cannot import) and were
# quality-proven under transformers 4.57.3 by local CPU gold-rank checks.
# matrix_pod.sh routes legacy4x units to an isolated 4.57.3 venv (the proven
# surya pattern). Any other env is rejected loudly.
ENVS = ("default", "legacy4x")
EMBEDDING_TYPES = ("multi", "single", "dual")

# Aggregation order == default staging order of the plan output (cheap/central
# colpali-engine rows first, METHODS section 4.2 "Staging"). The driver's
# --models filter controls what actually runs; this is presentation order only.
WRAPPER_MODULES: tuple[str, ...] = (
    "docrobust.retrieval.colpali_family",
    "docrobust.retrieval.multi_vector_v2",
    "docrobust.retrieval.single_vector",
    "docrobust.retrieval.ocr_baselines",
    "docrobust.retrieval.nemo_colembed",
)

_REQUIRED_KEYS = ("model_id", "wrapper", "embedding_type")


class ModelRegistryError(RuntimeError):
    """Aggregation failed: missing/broken wrapper modules or invalid specs."""


def probe_modules(modules: Iterable[str] | None = None) -> dict[str, str]:
    """{module_name: "ok (N rows)" | "missing" | "broken: <err>"} — no raising.

    Used by the driver's --plan output and by pre-flight checks while the
    wrapper modules are still being landed by their agents.
    """
    out: dict[str, str] = {}
    for name in WRAPPER_MODULES if modules is None else tuple(modules):
        try:
            mod = importlib.import_module(name)
        except ModuleNotFoundError as exc:
            out[name] = "missing" if exc.name == name else f"broken: {type(exc).__name__}: {exc}"
            continue
        except Exception as exc:  # noqa: BLE001 — report, never crash a probe
            out[name] = f"broken: {type(exc).__name__}: {exc}"
            continue
        specs = getattr(mod, "MODEL_SPECS", None)
        if not isinstance(specs, dict):
            out[name] = "broken: no module-level MODEL_SPECS dict"
        else:
            out[name] = f"ok ({len(specs)} rows)"
    return out


def _normalize_spec(key: str, spec: Mapping[str, Any], module: str) -> dict[str, Any]:
    if not isinstance(spec, Mapping):
        raise ModelRegistryError(f"{module}: MODEL_SPECS[{key!r}] is not a dict")
    missing = [k for k in _REQUIRED_KEYS if k not in spec]
    if missing:
        raise ModelRegistryError(f"{module}: MODEL_SPECS[{key!r}] lacks required keys {missing}")
    out = dict(spec)
    if out["embedding_type"] not in EMBEDDING_TYPES:
        raise ModelRegistryError(
            f"{module}: MODEL_SPECS[{key!r}] embedding_type {out['embedding_type']!r} "
            f"not in {EMBEDDING_TYPES}"
        )
    out.setdefault("env", "default")
    if out["env"] not in ENVS:
        raise ModelRegistryError(
            f"{module}: MODEL_SPECS[{key!r}] env {out['env']!r} not in {ENVS}"
        )
    modes = out.get("modes")
    if modes is not None:
        modes = [str(m) for m in modes]
        if not modes:
            raise ModelRegistryError(f"{module}: MODEL_SPECS[{key!r}] has an empty modes list")
        out["modes"] = modes
    if out["embedding_type"] == "dual" and not modes:
        raise ModelRegistryError(
            f"{module}: MODEL_SPECS[{key!r}] embedding_type 'dual' requires a modes list"
        )
    out.setdefault("revision", None)
    out.setdefault("batch_default", 4)
    out.setdefault("grid", "full")
    if out["grid"] not in ("full", "reduced"):
        raise ModelRegistryError(
            f"{module}: MODEL_SPECS[{key!r}] grid {out['grid']!r} not in ('full', 'reduced')"
        )
    out["module"] = module
    return out


def load_specs(modules: Iterable[str] | None = None) -> dict[str, dict[str, Any]]:
    """Aggregate MODEL_SPECS across the wrapper modules (import-on-call).

    Raises ModelRegistryError listing EVERY missing/broken module (not just the
    first), and on duplicate row keys or malformed specs. Returns row keys in
    module order, preserving each module's own insertion order.
    """
    module_names = WRAPPER_MODULES if modules is None else tuple(modules)
    specs: dict[str, dict[str, Any]] = {}
    provider: dict[str, str] = {}
    problems: list[str] = []
    for name in module_names:
        try:
            mod = importlib.import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name == name:
                problems.append(f"{name}: module not found (wrapper not landed yet?)")
            else:
                problems.append(f"{name}: import failed — {type(exc).__name__}: {exc}")
            continue
        except Exception as exc:  # noqa: BLE001 — aggregate, then raise once
            problems.append(f"{name}: import failed — {type(exc).__name__}: {exc}")
            continue
        mod_specs = getattr(mod, "MODEL_SPECS", None)
        if not isinstance(mod_specs, dict):
            problems.append(f"{name}: no module-level MODEL_SPECS dict")
            continue
        for key, spec in mod_specs.items():
            if key in specs:
                raise ModelRegistryError(
                    f"duplicate result-row key {key!r}: exported by both "
                    f"{provider[key]} and {name}"
                )
            specs[key] = _normalize_spec(key, spec, name)
            provider[key] = name
    if problems:
        raise ModelRegistryError(
            "model registry aggregation failed for "
            f"{len(problems)} of {len(module_names)} wrapper modules:\n  - "
            + "\n  - ".join(problems)
        )
    return specs


def rows(modules: Iterable[str] | None = None) -> list[str]:
    """All result-row keys, in module/staging order."""
    return list(load_specs(modules))


def get_spec(key: str, modules: Iterable[str] | None = None) -> dict[str, Any]:
    specs = load_specs(modules)
    try:
        return specs[key]
    except KeyError:
        raise KeyError(f"unknown result-row key {key!r}; known: {sorted(specs)}") from None


def env_of(key: str, modules: Iterable[str] | None = None) -> str:
    """Always 'default' since the 2026-07-08 nemo-legacy retirement.

    Kept for driver compatibility: scripts/run_matrix.py's python-override
    routing keys off this value, and its deletion is owned by the driver
    build. Every normalized spec is validated against ENVS, so a stray
    'nemo-legacy' spec fails aggregation instead of silently re-enabling
    the retired routing.
    """
    return get_spec(key, modules)["env"]


def expected_scoring(spec: Mapping[str, Any], mode: str | None = None) -> str | None:
    """The scoring kind implied by the spec ('maxsim'/'dot'), or None if per-mode."""
    et = spec["embedding_type"]
    if et == "multi":
        return "maxsim"
    if et == "single":
        return "dot"
    if mode is not None:  # dual: the mode name decides
        low = mode.lower()
        if "multi" in low or "maxsim" in low or "late" in low:
            return "maxsim"
        if "single" in low or "dot" in low or "dense" in low:
            return "dot"
    return None


def build_retriever(
    spec: Mapping[str, Any],
    *,
    mode: str | None = None,
    device: str | None = None,
    dtype: Any = None,
) -> Any:
    """Instantiate a spec's wrapper, passing only kwargs its signature accepts.

    Wrapper factories differ across the concurrently-built modules; this
    inspects the callable and forwards model_id (positionally, when a
    positional parameter exists) plus any of revision/device/dtype/mode that
    the factory can take — so a wrapper that ignores e.g. dtype never breaks
    the driver.
    """
    wrapper = spec["wrapper"]
    if not callable(wrapper):
        raise TypeError(
            f"spec for {spec.get('model_id')!r} has a non-callable wrapper: {wrapper!r}"
        )
    try:
        sig = inspect.signature(wrapper)
    except (TypeError, ValueError):
        sig = None

    def _accepts(name: str) -> bool:
        if sig is None:
            return True  # builtins/uninspectable: optimistic, wrapper's contract
        params = sig.parameters.values()
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
            return True
        return name in sig.parameters

    kwargs: dict[str, Any] = {}
    for name, value in (
        ("revision", spec.get("revision")),
        ("device", device),
        ("dtype", dtype),
        ("mode", mode),
    ):
        if value is not None and _accepts(name):
            kwargs[name] = value

    takes_positional = sig is None or any(
        p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        and p.name not in kwargs
        for p in sig.parameters.values()
    )
    if takes_positional:
        return wrapper(spec["model_id"], **kwargs)
    return wrapper(**kwargs)
