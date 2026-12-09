"""
research/ablation.py — the ablation grid from GCP-GraphRAG_Experimental_Design.md
Section 5, expressed as sweepable config overrides that research/runner.py
applies on top of a base configuration dict (the same shape as the UI's
ConfigPayload / DEFAULT_CONFIG).
"""

ABLATION_GRID = {
    "gcp_weights": {
        "param_path": ("relevance_weight", "coherence_weight", "provenance_weight"),
        "values": [
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.5, 0.3, 0.2),     # current platform default
            (0.33, 0.33, 0.33),
        ],
        "isolates": "Whether the composite (alpha,beta,gamma) objective beats any single term alone.",
    },
    "token_budget": {
        "param_path": ("context_length",),
        "values": [(1024,), (2048,), (4096,), (8192,)],
        "isolates": "Quality-vs-budget curve — GCP's advantage should grow as budget shrinks.",
    },
    "gat_layers": {
        "param_path": ("num_gat_layers",),
        "values": [(1,), (2,), (3,)],
        "isolates": "Diminishing returns / oversmoothing as GAT depth increases.",
    },
    "gat_heads": {
        "param_path": ("num_heads",),
        "values": [(2,), (4,), (8,)],
        "isolates": "Sensitivity to the number of attention heads.",
    },
    "top_k": {
        "param_path": ("top_k",),
        "values": [(5,), (8,), (15,), (30,)],
        "isolates": "Shows GCP isn't just a fancy way of picking a smaller K.",
    },
    "solver": {
        "param_path": ("solver",),
        "values": [("greedy",), ("exact",)],
        "isolates": "RQ6 — quantifies the greedy approximation gap vs. an exact DP knapsack "
                    "(exact solver only tractable on graphs with <=50 nodes; see exact_solver.py).",
    },
    # ── Beyond the design doc's Section 5 (added per the model-switching
    # feature request) — these two go further than the doc's literal guidance
    # of "pick one LLM as primary and note if results differ" (Section 6): they
    # make that comparison quantitative instead of a footnote. Note the
    # difference from every other row above: changing the embedding backbone
    # changes the vector space itself, so research/runner.py re-encodes the
    # whole corpus once per value in this dimension (see run_ablation()) —
    # every other dimension reuses the same pre-computed embeddings matrix.
    "embedding_backbone": {
        "param_path": ("text_model",),
        "values": [("bge-m3",), ("muril",), ("mdeberta",), ("sentence-transformers",)],
        "isolates": "Whether BGE-M3's claimed SOTA multilingual embeddings actually beat "
                    "the paper-proposed mDeBERTa-v3, MuRIL, or plain mpnet on THIS corpus/"
                    "task — measured, not asserted. mdeberta is the encoder named in the "
                    "conference paper itself (see model_registry.PAPER_BASELINE).",
    },
    "generation_backbone": {
        "param_path": ("decoder",),
        "values": [("mistral",), ("phi3:mini",), ("mixtral",), ("deepseek-r1",)],
        "isolates": "Whether answer quality is sensitive to the LLM backbone at a fixed "
                    "retrieval+pruning configuration — turns the design doc's Section 6 "
                    "guidance ('note LLM used per run... pick one as primary and note if "
                    "results differ') into an actual quantitative comparison.",
    },
}


def apply_ablation_value(base_cfg: dict, dimension: str, value_tuple) -> dict:
    """Returns a shallow-copied config dict with `dimension` overridden to
    `value_tuple`, leaving every other hyperparameter at its base value."""
    spec = ABLATION_GRID[dimension]
    cfg = dict(base_cfg)
    for key, val in zip(spec["param_path"], value_tuple):
        cfg[key] = val
    return cfg


def iter_ablation_configs(dimension: str, base_cfg: dict):
    if dimension not in ABLATION_GRID:
        raise ValueError(f"Unknown ablation dimension '{dimension}'. Choose from {list(ABLATION_GRID)}")
    for value_tuple in ABLATION_GRID[dimension]["values"]:
        yield value_tuple, apply_ablation_value(base_cfg, dimension, value_tuple)
