"""
GCP-GraphRAG configuration — EAAI submission values.

All hyperparameters match tab:hyper exactly:
  α=0.4, β=0.3, γ=0.2, δ=0.1  (utility weights, Eq. 4)
  K=8, ε=0.04, c=0             (QGCP Algorithm 1)
  τ_s=0.60, τ_m=0.55, τ_x=0.60 (edge thresholds)
  τ_a=0.10                      (cosine attention temperature)
  λ=0.5                         (provenance prior weight, Eq. 10)
  w_a=0.4, w_r=0.2, w_c=0.4    (provenance sub-weights, Eq. 12)
  τ_r=365d                      (recency decay)
  L=2, H=4, d'=1024             (PA-HGAT architecture)

Changes vs original:
  - GCPConfig: α=0.4, β=0.3, γ=0.2, δ=0.1 (were 0.35/0.25/0.15/0.25)
  - GCPConfig: density_floor ε=0.04 (was 0.01), seed_enum_size c=0 (was 1)
  - GraphConfig: edge_threshold τ_s=0.60, cross_lingual_threshold τ_x=0.60
  - GraphConfig: cosine_temp τ_a=0.10, cosine_temp_modal τ_m=0.55
  - RetrievalConfig: top_k K=8 (was 20)
"""

from dataclasses import dataclass, field


@dataclass
class EmbeddingConfig:
    # Text encoder — BGE-M3 (1024-dim, multilingual, CPU-safe on Pascal)
    text_model: str = "BAAI/bge-m3"
    # Vision-language encoder
    vision_model: str = "openai/clip-vit-base-patch32"
    # Speech encoder
    audio_model: str = "openai/whisper-medium"
    # Shared projection dimension (BGE-M3 and CLIP both project to 1024)
    embedding_dim: int = 1024
    # Maximum sequence length for text
    max_seq_length: int = 512
    # Batch size for corpus encoding
    batch_size: int = 32
    use_gpu: bool = True   # auto-falls back to CPU if CUDA is unavailable (see embedder._detect_device)


@dataclass
class RetrievalConfig:
    # K=8 (tab:hyper) — number of candidates for QGCP selection
    top_k: int = 8
    # FAISS index type: "flat" (exact, O(Nd)/query) for ≤10^5 docs
    faiss_index_type: str = "flat"
    # IVF nlist parameter (only used when faiss_index_type == "ivf")
    ivf_nlist: int = 100


@dataclass
class GraphConfig:
    # τ_s=0.60 — cosine similarity threshold for semantic edges (Eq. 7)
    edge_threshold: float = 0.60
    # τ_x=0.60 — cross-lingual edge threshold (Eq. 7, 4th edge type)
    cross_lingual_threshold: float = 0.60
    # L=2 — number of PA-HGAT propagation layers (Eq. 9)
    num_gat_layers: int = 2
    # H=4 — one head per relation type (semantic, structural, cross-modal, cross-lingual)
    # Parameter-free (W_r = I)
    num_heads: int = 4
    # d'=1024 — PA-HGAT hidden dimension (= embedding_dim since W_r = I)
    hidden_dim: int = 1024
    # τ_a=0.10 — cosine attention temperature for semantic head (Eq. 10)
    cosine_temp: float = 0.10
    # τ_m=0.55 — temperature for cross-modal head (Eq. 10)
    cosine_temp_modal: float = 0.55
    # τ_x=0.60 — temperature for cross-lingual head (matches edge threshold)
    cosine_temp_lingual: float = 0.60
    # λ=0.5 — provenance prior weight in attention score (Eq. 10)
    provenance_lambda: float = 0.5
    # w_a=0.4, w_r=0.2, w_c=0.4 — provenance sub-weights (Eq. 12)
    prov_weight_authority: float = 0.4
    prov_weight_recency: float = 0.2
    prov_weight_corr: float = 0.4
    # τ_r=365d — recency decay (Eq. 12)
    prov_recency_tau: float = 365.0
    # Legacy: kept for backward compat
    leaky_relu_slope: float = 0.2
    attention_dropout: float = 0.1


@dataclass
class GCPConfig:
    # ── Utility weights — must sum to 1.0 (Eq. 4) ─────────────────────────
    # α=0.4: query relevance
    relevance_weight: float = 0.4
    # β=0.3: graph coherence
    coherence_weight: float = 0.3
    # γ=0.2: provenance
    provenance_weight: float = 0.2
    # δ=0.1: facility-location diversity D(S) (Eq. 5)
    diversity_weight: float = 0.1

    # ── Algorithm 1 control ─────────────────────────────────────────────────
    # ε=0.04: marginal-density floor — greedy stops when Δ(v|S)/t(v) < ε
    density_floor: float = 0.04
    # c=0: seed enumeration size — c=0 → pure greedy from ∅ (½(1-1/e) bound)
    # c=3 is the optional stronger bound ((1-1/e)); use --method gcp_c3
    seed_enum_size: int = 0

    # ── Token budget ────────────────────────────────────────────────────────
    max_tokens_per_unit: int = 256
    solver: str = "greedy"


@dataclass
class ModelConfig:
    # Decoder model (Ollama tag) — Mistral-7B 4-bit quantized
    decoder: str = "mistral:7b-instruct-q4_K_M"
    # T_ctx=4096 (default budget)
    context_length: int = 4096
    # T_s=256 reserved for system prompt + template
    system_prompt_tokens: int = 256
    max_new_tokens: int = 512
    # Greedy decode (temperature=0) per paper §4.4
    temperature: float = 0.0
    top_p: float = 1.0


@dataclass
class PipelineConfig:
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    gcp: GCPConfig = field(default_factory=GCPConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    # Device: "cpu" (Pascal Quadro P4000, sm_61 — no flash attention)
    device: str = "cpu"
    seed: int = 42
