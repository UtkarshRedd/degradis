"""Retrieval evaluation harness (Phase 2, W5).

Modules:
- base:           Retriever protocol + torch scoring primitives (MaxSim / dot)
- colpali_family: wrapper over colpali-engine models (ColSmol now, ColQwen2/2.5 later)
- matrices:       score-matrix persistence (METHODS section 4.8)
- corpus:         corpus/query/qrels loading + pinned-revision HF export
- runner:         evaluate() — embed, score, persist, metric rows

Heavy imports (torch, colpali_engine) are confined to base/colpali_family and
loaded lazily where possible so the data/eval stack stays importable without a
GPU environment.
"""
