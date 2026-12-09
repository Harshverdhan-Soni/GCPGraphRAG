"""
research — TKDE/ESWA-grade experimental evaluation for GCP-GraphRAG.

Implements the plan in the two design documents shipped at the repo root:
  - GCP-GraphRAG_Benchmark_Data_Guide.md     (dataset acquisition / conversion)
  - GCP-GraphRAG_Experimental_Design.md      (RQs, baselines, metrics, ablations, protocol)

This module is additive: it does not change the behaviour of the production
`pipeline.py` / `server.py` `/run` endpoints used by the interactive UI, and it
does not touch the existing 7-test `benchmark_suite.py` quick-check suite.
It adds a second, heavier-weight evaluation harness intended for generating
numbers that can be reported in a paper (mean +/- std over seeds, significance
tests, baseline comparisons, ablations).
"""
