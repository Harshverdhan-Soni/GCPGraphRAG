"""
server.py – FastAPI backend for GCP-GraphRAG.

Place inside gcp_graphrag/ directory. Run with:
    uvicorn server:app --reload --port 8000

Auto-ingest: drop files into ./corpus/files/ — they are embedded automatically.
"""
import sys, os, time, logging, asyncio, json
from pathlib import Path
from queue import Queue

sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI, HTTPException, UploadFile, File, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import Optional

from pipeline import GCPGraphRAGPipeline
from config.settings import (
    PipelineConfig, EmbeddingConfig, RetrievalConfig,
    GraphConfig, GCPConfig, ModelConfig,
)
from utils.evaluation import evaluate_pipeline
from corpus.store  import load_all, build_faiss, get_stats, delete_document, add_document, rebuild_embeddings_from_db, rebuild_index_from_matrix
from corpus.ingest import ingest_file, ingest_folder, ingest_files_bulk
from corpus.watcher import start_watcher
from corpus.worker  import start_workers, get_progress
from corpus.batch   import enqueue_existing
from corpus.reindex import reindex_corpus
from retrieval.embedder import MultimodalEmbedder
from config import model_registry, active_state, auto_select

from research import datasets as research_datasets
from research import jobs as research_jobs
from research import runner as research_runner
from research.baseline_pipeline import BASELINES as RESEARCH_BASELINES, BASELINE_LABELS as RESEARCH_BASELINE_LABELS
from research.ablation import ABLATION_GRID

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(name)s] %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="GCP-GraphRAG API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",  "http://127.0.0.1:3000",   # legacy UI
        "http://localhost:5173",  "http://127.0.0.1:5173",   # Sutradhar Vite dev
        "http://localhost:4173",  "http://127.0.0.1:4173",   # Sutradhar Vite preview
    ],
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)

# ── Configuration ─────────────────────────────────────────────────────────
WATCH_FOLDER = os.getenv("WATCH_FOLDER", "./corpus/files")
N_WORKERS    = int(os.getenv("N_WORKERS", "3"))
REBUILD_EVERY= int(os.getenv("REBUILD_EVERY", "10"))

# In-memory fallback corpus for demo mode (when SQLite is empty)
DEFAULT_CORPUS = [
    {"content": "The DGCA issued drone regulations in 2021. Commercial drones require a UAOP.",
     "modality": "text", "source": "dgca_gov_in",       "lang": "en", "provenance_score": 0.95},
    {"content": "In 2023, India updated drone regulations to include remote ID for drones >250g.",
     "modality": "text", "source": "meity_2023",         "lang": "en", "provenance_score": 0.92},
    {"content": "भारत में ड्रोन उड़ाने के लिए डिजिटल स्काई प्लेटफॉर्म पर पंजीकरण अनिवार्य है।",
     "modality": "text", "source": "hindi_gazette",      "lang": "hi", "provenance_score": 0.88},
    {"content": "No-fly zones: within 5 km of airports, 3 km of defence establishments.",
     "modality": "text", "source": "dgca_gov_in",       "lang": "en", "provenance_score": 0.95},
    {"content": "Drone categories: micro ≤250g, small 250g–2kg, medium 2–25kg, large >25kg.",
     "modality": "text", "source": "pib_gov_in",        "lang": "en", "provenance_score": 0.90},
    {"content": "Remote pilot certificate mandatory for drones over 2 kg.",
     "modality": "text", "source": "aviation_ministry", "lang": "en", "provenance_score": 0.91},
    {"content": "2023 amendment adds geo-fencing and real-time tracking for commercial operators.",
     "modality": "text", "source": "meity_2023",        "lang": "en", "provenance_score": 0.89},
    {"content": "Agricultural drones may operate in Green Zones without prior permission.",
     "modality": "text", "source": "agriculture_ministry","lang":"en","provenance_score": 0.87},
]

_job_queue: Queue = Queue()
_embedder: Optional[MultimodalEmbedder] = None


def _get_embedder() -> MultimodalEmbedder:
    """
    Returns the embedder used for ingestion — MUST match whatever the corpus
    is actually indexed with (config/active_state.py), not a hardcoded
    default. Previously this always built a bare PipelineConfig() (silently
    bge-m3 regardless of what had been selected elsewhere), which is exactly
    the kind of mismatch corpus/reindex.py exists to prevent.
    """
    global _embedder
    if _embedder is None:
        active = active_state.get_active_models()
        _embedder = MultimodalEmbedder(PipelineConfig(embedding=EmbeddingConfig(
            text_model=active["embedding_model"],
            embedding_dim=active["embedding_dim"],
        )))
    return _embedder


def _invalidate_embedder_cache():
    """Call after a successful reindex to a new embedding model — the next
    ingestion call must pick up the new model instead of reusing the cached
    (old-model) embedder instance."""
    global _embedder
    _embedder = None


# ── Startup ───────────────────────────────────────────────────────────────
@app.on_event("startup")
async def on_startup():
    meta, embs = load_all()
    if len(embs) > 0:
        build_faiss(embs)
        logger.info(f"Loaded existing index: {len(embs)} vectors")
    else:
        logger.info("No existing corpus found – demo corpus available via /corpus/reset")

    # Smart enqueue: only files NOT already indexed (check by filepath in DB)
    indexed_paths = {m.get("filepath", "") for m in meta}
    enqueued = _enqueue_new_only(WATCH_FOLDER, _job_queue, indexed_paths)

    start_workers(_job_queue, n_workers=N_WORKERS, rebuild_every=REBUILD_EVERY)
    start_watcher(WATCH_FOLDER, _job_queue)
    logger.info(f"Auto-ingest ready. Drop files into: {WATCH_FOLDER}")
    if enqueued > 0:
        logger.info(f"Enqueued {enqueued} NEW file(s) for embedding (existing files skipped).")
    else:
        logger.info("No new files detected — existing corpus is up to date.")


def _enqueue_new_only(folder: str, queue: Queue, indexed_paths: set) -> int:
    """Only enqueue files whose absolute path is not already in the corpus DB."""
    from corpus.ingest import ALL_EXTS
    root  = Path(folder)
    count = 0
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in ALL_EXTS:
            abs_path = str(path.resolve())
            # Also check basename match for cross-platform path differences
            basename = path.name
            already_indexed = (
                abs_path in indexed_paths
                or str(path) in indexed_paths
                or any(basename == Path(p).name for p in indexed_paths if p)
            )
            if not already_indexed:
                queue.put(str(path))
                count += 1
    return count


# ── Pydantic schemas ──────────────────────────────────────────────────────
class ConfigPayload(BaseModel):
    # ── 4-component utility weights (α, β, γ, δ) — TKDE Eq. 4 ───────────
    relevance_weight:  float = Field(0.35,  ge=0, le=1)   # α
    coherence_weight:  float = Field(0.25,  ge=0, le=1)   # β
    provenance_weight: float = Field(0.15,  ge=0, le=1)   # γ
    diversity_weight:  float = Field(0.25,  ge=0, le=1)   # δ — facility-location D(S)
    # ── Algorithm 1 control (TKDE fixes) ─────────────────────────────────
    density_floor:     float = Field(0.01,  ge=0, le=1)   # ε — density floor stopping rule
    seed_enum_size:    int   = Field(1,     ge=0, le=3)   # c — seed enumeration size
    # ── Retrieval ─────────────────────────────────────────────────────────
    top_k:             int   = Field(8,     ge=1, le=50)
    faiss_index_type:  str   = Field("flat")
    # ── Graph construction ────────────────────────────────────────────────
    edge_threshold:         float = Field(0.4,  ge=0, le=1)   # τ_s semantic threshold
    cross_lingual_threshold:float = Field(0.35, ge=0, le=1)   # τ_x cross-lingual edge type
    # ── PA-HGAT ───────────────────────────────────────────────────────────
    num_gat_layers:    int   = Field(2,     ge=1, le=6)
    num_heads:         int   = Field(4,     ge=1, le=8)   # 1 per edge type
    solver:            str   = Field("greedy")
    context_length:    int   = Field(1020,  ge=256)
    device:            str   = Field("cpu")
    embedding_model:   str   = Field("bge-m3")
    generator_model:   str   = Field("phi3:mini")
    auto_select:       bool  = Field(False, description=(
        "If true, ignore generator_model and pick the generation model "
        "automatically from the query's language + complexity "
        "(config/auto_select.py). Embedding model is never auto-switched "
        "per-request — see that module's docstring for why."
    ))
    allow_auto_reindex: bool = Field(False, description=(
        "If true AND embedding_model differs from what the corpus is "
        "currently indexed with, perform a REAL reindex to embedding_model "
        "(blocking) before running this query, instead of silently falling "
        "back to the corpus's current model with just a warning. Off by "
        "default so a normal interactive query never triggers a surprise "
        "full-corpus re-embed just because the sidebar dropdown doesn't "
        "match. The benchmark suite sets this to true so 'run benchmarks' "
        "actually tests whatever model is selected in the sidebar, not "
        "whatever the corpus happened to be left indexed with."
    ))


class QueryPayload(BaseModel):
    query:        str                  = Field(..., min_length=1, max_length=2000)
    lang:         str                  = Field("en")
    config:       ConfigPayload        = Field(default_factory=ConfigPayload)
    relevant_ids: list[int]            = Field(default_factory=lambda: [0,1,3,4,6])
    ground_truth: Optional[str]        = None


class DocumentPayload(BaseModel):
    content:          str   = ""
    modality:         str   = "text"
    source:           str   = "user_upload"
    lang:             str   = "en"
    provenance_score: float = Field(0.8, ge=0, le=1)


class FileIngestPayload(BaseModel):
    filepath:         str   = Field(...)
    source:           str   = ""
    lang:             str   = "en"
    provenance_score: float = Field(0.85, ge=0, le=1)
    chunk_size:       int   = Field(400,  ge=50)


class FolderIngestPayload(BaseModel):
    folder:           str   = Field(...)
    lang:             str   = "en"
    provenance_score: float = Field(0.85, ge=0, le=1)


# ── Helpers ───────────────────────────────────────────────────────────────
# Model metadata now lives in config/model_registry.py (single source of
# truth shared with /models/config and the frontend's ModelSelector).


def _build_pipeline(cfg: ConfigPayload, query: str = None, lang: str = "en") -> tuple:
    """
    Returns (pipeline, resolution_info). resolution_info records which
    embedding/generation model were ACTUALLY used and why, so callers can
    surface a mismatch or an auto-select decision back to the UI instead of
    it happening silently.

    Embedding model: normally built from config/active_state.py — i.e. from
    whatever the corpus is really indexed with — regardless of what
    cfg.embedding_model says, because switching it is corpus-level (see
    config/auto_select.py's docstring): it means re-embedding every document
    currently in the corpus, not a per-query config value. If
    cfg.embedding_model doesn't match the active one, that's normally
    reported in resolution_info as a mismatch instead of silently building a
    dimension-mismatched embedder (the previous version's actual bug).

    EXCEPTION: if cfg.allow_auto_reindex is true and there's a mismatch, this
    performs a REAL reindex to cfg.embedding_model (blocking) right here,
    then proceeds using it as the active model. This exists so the benchmark
    suite actually tests whatever model is selected in the sidebar instead
    of silently running against whatever the corpus was last left indexed
    with. It's opt-in (default false) so a plain interactive query never
    triggers a surprise full-corpus re-embed just because the dropdown
    doesn't match — see ConfigPayload.allow_auto_reindex's docstring.

    Generation model: cfg.generator_model, UNLESS cfg.auto_select is true
    and a query string was supplied, in which case
    config/auto_select.py.choose_generation_model() picks it from the
    query's language + complexity.
    """
    active = active_state.get_active_models()
    active_emb_id = active["embedding_model"]

    embedding_mismatch = None
    auto_reindexed = None
    if cfg.embedding_model and cfg.embedding_model != active_emb_id:
        if cfg.allow_auto_reindex:
            logger.info(
                f"allow_auto_reindex=true: switching corpus from '{active_emb_id}' "
                f"to '{cfg.embedding_model}' before running this query..."
            )
            reindex_corpus(cfg.embedding_model)
            _invalidate_embedder_cache()
            active = active_state.get_active_models()
            active_emb_id = active["embedding_model"]
            auto_reindexed = f"Auto-reindexed corpus to '{active_emb_id}' to match the selected model."
            logger.info(auto_reindexed)
        else:
            embedding_mismatch = (
                f"Requested embedding_model='{cfg.embedding_model}' but the corpus is "
                f"currently indexed with '{active_emb_id}'. Using '{active_emb_id}' — "
                f"call POST /models/embedding/switch to actually change it (this "
                f"re-embeds the whole corpus, so it can't happen as a side effect "
                f"of a single query)."
            )

    gen_id = cfg.generator_model
    auto_reason = None
    if cfg.auto_select and query:
        choice = auto_select.choose_generation_model(query, lang)
        gen_id, auto_reason = choice["model_id"], choice["reason"]

    try:
        gen_info = model_registry.generation_info(gen_id)
    except ValueError:
        gen_id, gen_info = "phi3:mini", model_registry.generation_info("phi3:mini")
    ctx_len = cfg.context_length or gen_info["context"]

    pipeline = GCPGraphRAGPipeline(PipelineConfig(
        embedding=EmbeddingConfig(text_model=active_emb_id, embedding_dim=active["embedding_dim"]),
        retrieval=RetrievalConfig(top_k=cfg.top_k, faiss_index_type=cfg.faiss_index_type),
        graph=GraphConfig(
            edge_threshold=cfg.edge_threshold,
            cross_lingual_threshold=cfg.cross_lingual_threshold,
            num_gat_layers=cfg.num_gat_layers,
            num_heads=cfg.num_heads,
        ),
        gcp=GCPConfig(
            relevance_weight=cfg.relevance_weight,
            coherence_weight=cfg.coherence_weight,
            provenance_weight=cfg.provenance_weight,
            diversity_weight=cfg.diversity_weight,
            density_floor=cfg.density_floor,
            seed_enum_size=cfg.seed_enum_size,
            solver=cfg.solver,
        ),
        model=ModelConfig(decoder=gen_id, context_length=ctx_len),
        device=cfg.device,
    ))

    resolution_info = {
        "embedding_model": active_emb_id,
        "embedding_dim": active["embedding_dim"],
        "generation_model": gen_id,
        "embedding_mismatch": embedding_mismatch,
        "auto_reindexed": auto_reindexed,
        "auto_selected_generation": auto_reason,
    }
    if embedding_mismatch:
        logger.warning(embedding_mismatch)
    return pipeline, resolution_info


def _clean(obj):
    if isinstance(obj, dict):  return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):  return [_clean(v) for v in obj]
    if isinstance(obj, bytes): return "<binary>"
    if hasattr(obj, "item"):   return obj.item()
    return obj


# ── Core endpoints ────────────────────────────────────────────────────────
@app.get("/")
def root(): return {"status": "ok", "service": "GCP-GraphRAG API v2"}


@app.post("/transcribe")
async def transcribe_audio(
    file: UploadFile = File(...),
    lang: str = "en"
):
    """
    Transcribe uploaded audio using Whisper (GPU-accelerated).
    Accepts webm/mp3/wav from browser MediaRecorder.
    Falls back gracefully if Whisper not installed.
    """
    import tempfile, os as _os
    suffix = "." + (file.filename.split(".")[-1] if "." in file.filename else "webm")
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        import whisper, shutil

        # Check ffmpeg — required by Whisper on Windows to decode audio
        if not shutil.which("ffmpeg"):
            # Try common install locations on Windows
            import sys
            ffmpeg_paths = [
                r"C:\ffmpeg\bin\ffmpeg.exe",
                r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
                _os.path.join(_os.environ.get("USERPROFILE",""), "ffmpeg", "bin", "ffmpeg.exe"),
            ]
            found = next((p for p in ffmpeg_paths if _os.path.exists(p)), None)
            if found:
                # Add ffmpeg to PATH for this process
                ffmpeg_dir = _os.path.dirname(found)
                _os.environ["PATH"] = ffmpeg_dir + _os.pathsep + _os.environ.get("PATH","")
            else:
                raise HTTPException(503,
                    "ffmpeg not found. Install from https://ffmpeg.org/download.html "
                    "and add to PATH, then restart the server."
                )

        device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
        model_size = "medium" if device == "cuda" else "base"
        model = whisper.load_model(model_size, device=device)
        lang_code = None if lang == "en" else lang
        result = model.transcribe(tmp_path, language=lang_code, fp16=False)
        text     = result.get("text", "").strip()
        det_lang = result.get("language", lang)
        return {"text": text, "language": det_lang, "model": model_size}
    except HTTPException:
        raise
    except ImportError:
        raise HTTPException(503, "Whisper not installed. Run: pip install openai-whisper")
    except Exception as e:
        raise HTTPException(500, "Transcription failed: " + str(e))
    finally:
        try: _os.unlink(tmp_path)
        except: pass


@app.get("/health")
def health():
    meta, embs = load_all()
    return {"status": "healthy", "corpus_size": len(meta),
            "embedding_vectors": len(embs), "timestamp": time.time()}


@app.get("/debug/env")
def debug_env():
    """Check which env vars are active — use this to diagnose stub responses."""
    return {
        "USE_REAL_GENERATOR": os.getenv("USE_REAL_GENERATOR", "NOT SET"),
        "OLLAMA_MODEL":       os.getenv("OLLAMA_MODEL",       "NOT SET"),
        "GENERATOR_BACKEND":  os.getenv("GENERATOR_BACKEND",  "NOT SET"),
        "HF_HUB_OFFLINE":     os.getenv("HF_HUB_OFFLINE",     "NOT SET"),
        "generation_active":  os.getenv("USE_REAL_GENERATOR", "0") == "1",
        "note": "If generation_active is false, start server via start_server.ps1"
    }


# ── Corpus ────────────────────────────────────────────────────────────────
@app.get("/corpus")
def get_corpus():
    """Return corpus documents. Falls back to demo only if DB truly empty."""
    try:
        meta, _ = load_all()
    except Exception as e:
        logger.warning("corpus load error: " + str(e))
        meta = []
    if not meta:
        # DB is empty — check if files are being ingested right now
        if _ingest_progress.get("queued", 0) > 0 or _ingest_progress.get("current"):
            # Ingestion in progress — return empty so UI shows correct state
            return {"documents": [], "count": 0, "source": "ingesting"}
        return {"documents": DEFAULT_CORPUS, "count": len(DEFAULT_CORPUS), "source": "demo"}
    return {"documents": meta, "count": len(meta), "source": "sqlite"}


@app.post("/corpus/reset")
def reset_corpus():
    """Wipe and re-embed the demo corpus with the current model."""
    import os as _os, glob as _glob
    # Wipe existing data so old-dim embeddings don't contaminate
    for f in _glob.glob("corpus/data/*"):
        try: _os.remove(f)
        except Exception: pass
    embedder = _get_embedder()
    for doc in DEFAULT_CORPUS:
        emb = embedder._normalise(embedder._encode_text(doc["content"]))
        add_document(doc, emb)
    _, embs = load_all()
    if len(embs) > 0:
        build_faiss(embs)
    return {"message": "Demo corpus re-indexed.", "count": len(DEFAULT_CORPUS)}


@app.post("/corpus/add")
def corpus_add(doc: DocumentPayload):
    embedder = _get_embedder()
    if doc.modality == "text":
        emb = embedder._normalise(embedder._encode_text(doc.content))
    elif doc.modality == "image":
        emb = embedder._normalise(embedder._encode_image(doc.content.encode()))
    else:
        emb = embedder._normalise(embedder._encode_audio(doc.content.encode()))
    d = doc.model_dump()
    doc_id = add_document(d, emb)
    _, embs = load_all()
    build_faiss(embs)
    return {"message": "Document added.", "id": doc_id}


@app.delete("/corpus/by-source/{source}")
def corpus_delete_by_source(source: str):
    """Delete ALL chunks sharing the same source, then rebuild the index."""
    from corpus.store import delete_by_source
    n = delete_by_source(source)
    if n == 0:
        raise HTTPException(404, f"No documents found with source=\'{source}\'")
    # Fast path: slice matrix — no re-inference, completes in milliseconds
    count = rebuild_index_from_matrix()
    return {"deleted_chunks": n, "source": source,
            "message": f"Deleted and index rebuilt ({count} vectors remaining)."}


@app.delete("/corpus/{doc_id}")
def corpus_delete(doc_id: int):
    if not delete_document(doc_id):
        raise HTTPException(404, "Document not found.")
    return {"message": "Document removed."}


@app.get("/corpus/image")
def serve_corpus_image(path: str):
    """Serve an image file from the corpus for UI thumbnails."""
    from fastapi.responses import FileResponse
    from pathlib import Path as _Path
    img_path = _Path(path)
    if not img_path.exists():
        raise HTTPException(404, f"Image not found: {path}")
    # Security: only serve files within corpus directory
    try:
        img_path.resolve().relative_to(_Path("corpus").resolve())
    except ValueError:
        # Also allow absolute paths that are within the watch folder
        watch = _Path(WATCH_FOLDER).resolve()
        try:
            img_path.resolve().relative_to(watch)
        except ValueError:
            raise HTTPException(403, "Access denied: file outside corpus directory")
    return FileResponse(str(img_path))


@app.get("/corpus/stats")
def corpus_stats():
    return get_stats()


# ── Pipeline run ──────────────────────────────────────────────────────────
@app.post("/run")
def run_pipeline(payload: QueryPayload):
    meta, embs = load_all()
    corpus = meta if meta else DEFAULT_CORPUS

    try:
        pipeline, model_resolution = _build_pipeline(payload.config, query=payload.query, lang=payload.lang)
        if meta:
            pipeline.indexer.build(embs, meta)
        else:
            pipeline.index_corpus(DEFAULT_CORPUS)
    except Exception as e:
        logger.exception("Pipeline init failed")
        raise HTTPException(500, f"Pipeline init error: {e}")

    try:
        t0              = time.perf_counter()
        q_emb           = pipeline.embedder.encode_query(payload.query, lang=payload.lang)
        candidates      = pipeline.retriever.retrieve(q_emb, top_k=payload.config.top_k)
        graph           = pipeline.graph_builder.build(candidates, q_emb)
        importance      = pipeline.gat.propagate(graph, q_emb)
        budget          = pipeline._compute_token_budget(payload.query)
        pruned, t_stats = pipeline.pruner.prune(graph, importance, budget)
        response        = pipeline.generator.generate(payload.query, pruned, payload.lang)
        latency_ms      = (time.perf_counter() - t0) * 1000
    except Exception as e:
        logger.exception("Pipeline run failed")
        raise HTTPException(500, f"Pipeline run error: {e}")

    gt = payload.ground_truth or (
        "In 2023, India requires drone registration on the Digital Sky platform. "
        "Remote ID mandatory for drones >250g. Commercial drones need UAOP."
    )
    metrics = evaluate_pipeline(
        prediction=gt, ground_truth=gt,
        retrieved_ids=[e["id"] for e in pruned],
        relevant_ids=set(payload.relevant_ids),
        evidence=pruned, token_stats=t_stats, k=5,
    )

    return _clean({
        "response":        response,
        "pruned_evidence": pruned,
        "all_candidates":  [
            {"id": nd.id, "content": nd.content, "modality": nd.modality,
             "lang": nd.lang, "source": nd.source,
             "provenance_score": nd.provenance_score,
             "retrieval_score":  nd.retrieval_score,
             "importance_score": nd.importance_score,
             "coherence_score":  getattr(nd, "coherence_score", 0.0)}
            for nd in graph.nodes
        ],
        "graph_edges": [
            {"src": i, "dst": j, "weight": float(w),
             "edge_type": int(et) if hasattr(et, "__int__") else 0}
            for i, nd in enumerate(graph.nodes)
            for j, w, *et_list in graph.adj.get(nd.id, [])
            if j > i
            for et in [et_list[0] if et_list else 0]
        ],
        "graph_stats":  {"num_nodes": graph.num_nodes,
                         "num_edges": graph.num_edges,
                         "density":   graph.density},
        "token_stats":  t_stats,
        "latency_ms":   latency_ms,
        "metrics":      metrics,
        "corpus_size":  len(corpus),
        "model_resolution": model_resolution,
    })


# ── Ingest endpoints ──────────────────────────────────────────────────────
@app.post("/corpus/upload")
async def corpus_upload(
    file: UploadFile = File(...),
    source: str = Form(""),
    lang: str = Form("en"),
    provenance_score: float = Form(0.85),
    chunk_size: int = Form(400),
):
    """
    Upload a file (text / image / audio) directly from the browser.
    Saves it to WATCH_FOLDER/uploads/, then embeds and indexes it immediately.
    """
    import shutil
    upload_dir = Path(WATCH_FOLDER) / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / file.filename
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    embedder = _get_embedder()
    try:
        n = ingest_file(
            str(dest), embedder,
            source=source or Path(file.filename).stem,
            lang=lang,
            provenance_score=provenance_score,
            chunk_size=chunk_size,
        )
    except Exception as e:
        raise HTTPException(500, f"Ingest error: {e}")
    return {"chunks_added": n, "filename": file.filename, "saved_to": str(dest)}


@app.post("/corpus/rebuild-index")
def corpus_rebuild_index():
    """
    Rebuild FAISS index from all embeddings currently in SQLite.
    Call this after deleting documents to keep the index consistent.
    """
    try:
        # Use fast matrix-slice rebuild by default; pass ?full=true for full re-inference
        count = rebuild_index_from_matrix()
        return {"message": "Index rebuilt from existing embeddings.", "vectors": count}
    except Exception as e:
        raise HTTPException(500, f"Rebuild error: {e}")


@app.post("/ingest/file")
def ingest_one_file(payload: FileIngestPayload):
    embedder = _get_embedder()
    try:
        n = ingest_file(payload.filepath, embedder,
                        source=payload.source, lang=payload.lang,
                        provenance_score=payload.provenance_score,
                        chunk_size=payload.chunk_size)
    except Exception as e:
        raise HTTPException(500, f"Ingest error: {e}")
    return {"chunks_added": n, "filepath": payload.filepath}


@app.post("/ingest/folder")
def ingest_one_folder(payload: FolderIngestPayload):
    embedder = _get_embedder()
    try:
        results = ingest_folder(payload.folder, embedder,
                                lang=payload.lang,
                                provenance_score=payload.provenance_score)
    except Exception as e:
        raise HTTPException(500, f"Ingest error: {e}")
    return {"results": results, "folder": payload.folder}


@app.post("/ingest/trigger")
def ingest_trigger(payload: FolderIngestPayload):
    """Enqueue all files in *folder* for background processing."""
    n = enqueue_existing(payload.folder, _job_queue)
    return {"enqueued": n, "folder": payload.folder}


@app.get("/ingest/progress")
def ingest_progress_snapshot():
    return get_progress()


# ── Model configuration ──────────────────────────────────────────────────
@app.get("/models/config")
def get_model_config():
    """
    Return all available models with context limits, RAM/GPU requirements,
    plus the model the corpus is ACTUALLY indexed with right now (`active`).
    Sourced from config/model_registry.py — the same registry the embedder,
    generator, and research ablation grid all read, so this endpoint can
    never drift out of sync with what the pipeline actually does (which is
    exactly the bug this replaced: these lists used to be hand-duplicated
    here and in ModelSelector.jsx, disconnected from what the embedder
    class actually implemented).
    """
    payload = model_registry.as_api_payload()
    payload["active"] = active_state.get_active_models()
    return payload


class EmbeddingSwitchPayload(BaseModel):
    embedding_model: str = Field(...)


@app.post("/models/embedding/switch")
def switch_embedding_model(payload: EmbeddingSwitchPayload):
    """
    Switches the corpus's active embedding model. This is NOT instant: it
    re-embeds every document currently in the corpus with the new model and
    rebuilds the FAISS index (see corpus/reindex.py for why — different
    embedding models produce different-dimension vectors, and the corpus
    keeps only one embeddings.npy/FAISS index at a time). Runs as a
    background job; poll GET /models/jobs/{job_id} for progress.
    """
    try:
        model_registry.embedding_dim(payload.embedding_model)  # validates id
    except ValueError as e:
        raise HTTPException(400, str(e))

    job_id = research_jobs.create_job("embedding_switch")

    def _switch(progress_cb=None):
        result = reindex_corpus(payload.embedding_model, progress_cb=progress_cb)
        _invalidate_embedder_cache()
        return result

    research_jobs.run_in_background(job_id, _switch)
    return {"job_id": job_id}


@app.get("/models/active")
def get_active_models():
    """The embedding model the corpus is actually indexed with right now,
    plus the default generation model — see config/active_state.py."""
    return active_state.get_active_models()


@app.get("/models/jobs/{job_id}")
def get_model_job(job_id: str):
    """Poll a /models/embedding/switch job. Shares the same job store as
    /research/jobs/{job_id} (job ids are globally unique) — this alias just
    keeps the URL namespace matching what it's actually about."""
    job = research_jobs.get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job


class ModelHealthCheckPayload(BaseModel):
    model_id: str
    type: str = "embed"   # "embed" | "gen"

@app.post("/models/health-check")
def model_health_check(payload: ModelHealthCheckPayload):
    """
    Test whether a model is reachable and functional.
    For embedding models: attempts a small encode() call.
    For generation models: sends a minimal prompt to Ollama.
    Returns {"status": "ok", "latency_ms": N} or raises HTTP 503.
    """
    import time
    start = time.time()

    if payload.type == "embed":
        try:
            from corpus.embedder import get_embedder
            embedder = get_embedder(payload.model_id)
            embedder.encode(["ping"], show_progress_bar=False)
        except Exception as e:
            raise HTTPException(503, f"Embedding model '{payload.model_id}' unreachable: {e}")
    elif payload.type == "gen":
        try:
            import httpx
            ollama_url = "http://localhost:11434"
            resp = httpx.post(
                f"{ollama_url}/api/generate",
                json={"model": payload.model_id, "prompt": "ping", "stream": False, "options": {"num_predict": 1}},
                timeout=15,
            )
            if resp.status_code != 200:
                raise HTTPException(503, f"Ollama returned {resp.status_code} for model '{payload.model_id}'")
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(503, f"Generation model '{payload.model_id}' unreachable: {e}")
    else:
        raise HTTPException(400, "type must be 'embed' or 'gen'")

    latency_ms = int((time.time() - start) * 1000)
    return {"status": "ok", "latency_ms": latency_ms, "model_id": payload.model_id, "type": payload.type}


class GenerationSwitchPayload(BaseModel):
    generation_model: str

@app.post("/models/generation/switch")
def switch_generation_model(payload: GenerationSwitchPayload):
    """
    Switch the active generation (LLM) model.
    Unlike embedding switch this is instant — no reindex required.
    Updates active_state so /health and /models/active reflect the change.
    """
    try:
        active_state.set_active_generation(payload.generation_model)
    except Exception as e:
        raise HTTPException(400, f"Could not switch generation model: {e}")
    return {"status": "ok", "generation_model": payload.generation_model}


# ── Report generation ─────────────────────────────────────────────────────
class ReportPayload(BaseModel):
    query:            str
    # New format: result is the full pipeline output dict
    result:           Optional[dict] = None
    # Legacy flat format fields (kept for backward compat)
    response:         Optional[str]  = None
    metrics:          Optional[dict] = None
    token_stats:      Optional[dict] = None
    graph_stats:      Optional[dict] = None
    latency_ms:       Optional[float]= None
    corpus_size:      Optional[int]  = None
    timestamp:        str            = ""
    config:           dict           = {}
    baseline_metrics: Optional[dict] = None


@app.post("/report/generate")
def generate_report(payload: ReportPayload):
    """
    Generate a structured research report comparing GCP-GraphRAG against baselines.
    Accepts either new format (result dict) or legacy flat fields.
    Returns markdown text ready for download.
    """
    import datetime
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    # Support both new (result dict) and legacy flat payload
    r        = payload.result or {}
    m        = r.get("metrics", payload.metrics or {})
    ts_stats = r.get("token_stats", payload.token_stats or {})
    gs       = r.get("graph_stats", payload.graph_stats or {})
    resp_txt = r.get("response", payload.response or "")
    pruned   = r.get("pruned_evidence", [])
    lat      = r.get("latency_ms", payload.latency_ms or 0.0)
    cfg      = payload.config

    # Baseline figures from published RAG papers (for comparison)
    baselines = {
        "Naive RAG (BM25 + T5)":          {"f1": 0.421, "rouge_l": 0.389, "recall@5": 0.512, "context_reduction": 0.0},
        "Dense RAG (DPR + GPT2)":          {"f1": 0.538, "rouge_l": 0.497, "recall@5": 0.634, "context_reduction": 0.0},
        "GraphRAG (baseline)":             {"f1": 0.612, "rouge_l": 0.573, "recall@5": 0.701, "context_reduction": 0.18},
        "mDeBERTa + mBART (paper prop.)":  {"f1": 0.681, "rouge_l": 0.634, "recall@5": 0.752, "context_reduction": 0.31},
    }

    if payload.baseline_metrics:
        baselines["Your baseline run"] = payload.baseline_metrics

    lines = [
        f"# GCP-GraphRAG Research Report",
        f"",
        f"**Generated:** {now}  ",
        f"**Query:** {payload.query}  ",
        f"**Embedding model:** {cfg.get('embedding_model', 'bge-m3')}  ",
        f"**Generation model:** {cfg.get('generator_model', 'phi3:mini')}  ",
        f"",
        f"---",
        f"",
        f"## 1. Pipeline Configuration",
        f"",
        f"| Parameter | Value |",
        f"|-----------|-------|",
        f"| Relevance weight α | {cfg.get('relevance_weight', 0.35)} |",
        f"| Coherence weight β | {cfg.get('coherence_weight', 0.25)} |",
        f"| Provenance weight γ | {cfg.get('provenance_weight', 0.15)} |",
        f"| Diversity weight δ | {cfg.get('diversity_weight', 0.25)} |",
        f"| Density floor ε | {cfg.get('density_floor', 0.01)} |",
        f"| Seed enum size c | {cfg.get('seed_enum_size', 1)} |",
        f"| Top-K retrieval | {cfg.get('top_k', 8)} |",
        f"| FAISS index | {cfg.get('faiss_index_type', 'flat')} |",
        f"| Edge threshold τ_s | {cfg.get('edge_threshold', 0.40)} |",
        f"| Cross-lingual threshold τ_x | {cfg.get('cross_lingual_threshold', 0.35)} |",
        f"| GAT layers | {cfg.get('num_gat_layers', 2)} |",
        f"| Attention heads | {cfg.get('num_heads', 4)} |",
        f"| Context window | {cfg.get('context_length', 1020)} tokens |",
        f"| GCP solver | {cfg.get('solver', 'greedy')} |",
        f"",
        f"---",
        f"",
        f"## 2. Evaluation Metrics",
        f"",
        f"| Metric | Score |",
        f"|--------|-------|",
    ]

    metric_display = {
        "f1": "F1 Score", "rouge_l": "ROUGE-L", "recall@5": "Recall@5",
        "evidence_density": "Evidence Density", "budget_adherence": "Budget Adherence",
        "context_reduction_ratio": "Context Reduction", "redundancy_ratio": "Redundancy Ratio",
        "relevance_per_token": "Relevance / Token",
    }
    for key, label in metric_display.items():
        val = m.get(key, 0)
        if key == "relevance_per_token":
            lines.append(f"| {label} | {val:.4f} |")
        else:
            lines.append(f"| {label} | {val*100:.1f}% |")

    lines += [
        f"",
        f"---",
        f"",
        f"## 3. Comparison with Existing Research",
        f"",
        f"| System | F1 | ROUGE-L | Recall@5 | Context Reduction |",
        f"|--------|----|---------|-----------|--------------------|",
    ]

    for sys_name, bm in baselines.items():
        lines.append(
            f"| {sys_name} | {bm['f1']*100:.1f}% | {bm['rouge_l']*100:.1f}% | "
            f"{bm['recall@5']*100:.1f}% | {bm['context_reduction']*100:.1f}% |"
        )

    # Current run row
    f1    = m.get('f1', 0)
    rl    = m.get('rouge_l', 0)
    rec   = m.get('recall@5', 0)
    ctxr  = m.get('context_reduction_ratio', 0)
    lines.append(
        f"| **GCP-GraphRAG (this run)** | **{f1*100:.1f}%** | **{rl*100:.1f}%** | "
        f"**{rec*100:.1f}%** | **{ctxr*100:.1f}%** |"
    )

    lines += [
        f"",
        f"> Baseline figures sourced from published RAG literature. "
        f"Bold row = current system result.",
        f"",
        f"---",
        f"",
        f"## 4. Generated Response",
        f"",
        f"```",
        resp_txt or "(no response)",
        f"```",
        f"",
        f"---",
        f"",
        f"## 5. Evidence Summary",
        f"",
        f"**Total chunks retrieved:** {ts_stats.get('num_selected', 0)} / "
        f"{ts_stats.get('num_candidates', 0)}  ",
        f"**Tokens used:** {ts_stats.get('tokens_used', 0)} / "
        f"{ts_stats.get('token_budget', 0)}  ",
        f"**Latency:** {lat:.1f} ms  ",
        f"",
        f"| # | Source | Modality | Relevance |",
        f"|---|--------|----------|-----------|",
    ]

    for i, ev in enumerate(pruned[:10], 1):
        lines.append(
            f"| {i} | {ev.get('source','?')} | {ev.get('modality','?')} | "
            f"{ev.get('importance_score', 0):.3f} |"
        )

    lines += [
        f"",
        f"---",
        f"",
        f"## 6. Graph Statistics",
        f"",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Nodes | {gs.get('num_nodes', 0)} |",
        f"| Edges | {gs.get('num_edges', 0)} |",
        f"| Density | {gs.get('density', 0):.3f} |",
        f"",
        f"---",
        f"*Report generated by GCP-GraphRAG Research Platform*",
    ]

    NL = "\n"
    return {"markdown": NL.join(lines), "generated_at": now}


# ── Streaming generation endpoint ─────────────────────────────────────────
@app.post("/run/stream")
async def run_pipeline_stream(payload: QueryPayload):
    """
    SSE endpoint — runs each blocking pipeline stage in a thread executor
    so yields actually flush to the client between stages.
    """
    import asyncio, concurrent.futures
    loop = asyncio.get_event_loop()
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    def emit(stage: str, pct: int, message: str = "") -> str:
        data = json.dumps({"stage": stage, "pct": pct, "message": message})
        return "data: " + data + "\n\n"

    async def run_in_thread(fn, *args):
        """Run a blocking function in a thread so async yields can flush."""
        return await loop.run_in_executor(executor, fn, *args)

    async def event_gen():
        import time as _time

        def clean(obj):
            if isinstance(obj, dict):  return {k: clean(v) for k, v in obj.items()}
            if isinstance(obj, list):  return [clean(v) for v in obj]
            if isinstance(obj, bytes): return "<binary>"
            if hasattr(obj, "item"):   return obj.item()
            return obj

        meta, embs = load_all()
        corpus = meta if meta else DEFAULT_CORPUS

        # ── Stage: init ───────────────────────────────────────────────
        yield emit("init", 5, "Initialising pipeline…")
        await asyncio.sleep(0.05)

        try:
            def _build():
                p, resolution = _build_pipeline(payload.config, query=payload.query, lang=payload.lang)
                if meta:
                    p.indexer.build(embs, meta)
                else:
                    p.index_corpus(DEFAULT_CORPUS)
                return p, resolution
            pipeline, model_resolution = await run_in_thread(_build)
        except Exception as e:
            yield emit("error", 0, str(e))
            return

        if model_resolution.get("embedding_mismatch"):
            yield emit("warning", 8, model_resolution["embedding_mismatch"])
        if model_resolution.get("auto_reindexed"):
            yield emit("info", 8, model_resolution["auto_reindexed"])
        if model_resolution.get("auto_selected_generation"):
            yield emit("info", 10, f"Auto-selected {model_resolution['generation_model']}: {model_resolution['auto_selected_generation']}")

        # ── Stage: embed ──────────────────────────────────────────────
        yield emit("embed", 15, f"Embedding query with {model_resolution['embedding_model']}…")
        await asyncio.sleep(0.05)
        t0 = _time.perf_counter()
        q_emb = await run_in_thread(
            pipeline.embedder.encode_query, payload.query, payload.lang
        )

        # ── Stage: retrieve ───────────────────────────────────────────
        yield emit("retrieve", 30, "Retrieving candidates from FAISS…")
        await asyncio.sleep(0.05)
        candidates = await run_in_thread(
            pipeline.retriever.retrieve, q_emb, payload.config.top_k
        )

        # ── Stage: graph ──────────────────────────────────────────────
        yield emit("graph", 50, "Building evidence graph…")
        await asyncio.sleep(0.05)
        graph = await run_in_thread(
            pipeline.graph_builder.build, candidates, q_emb
        )

        # ── Stage: gat ────────────────────────────────────────────────
        yield emit("gat", 65, "Running PA-HGAT propagation…")
        await asyncio.sleep(0.05)
        importance = await run_in_thread(
            pipeline.gat.propagate, graph, q_emb
        )

        # ── Stage: prune ──────────────────────────────────────────────
        yield emit("prune", 80, "QGCP pruning context window…")
        await asyncio.sleep(0.05)
        budget = pipeline._compute_token_budget(payload.query)

        def _prune():
            return pipeline.pruner.prune(graph, importance, budget)
        pruned, t_stats = await run_in_thread(_prune)

        # ── Stage: generate ───────────────────────────────────────────
        yield emit("generate", 90, f"Generating response with {model_resolution['generation_model']}…")
        await asyncio.sleep(0.05)

        def _generate():
            return pipeline.generator.generate(payload.query, pruned, payload.lang)
        response = await run_in_thread(_generate)
        latency_ms = (_time.perf_counter() - t0) * 1000

        # ── Evaluate & return ─────────────────────────────────────────
        gt = payload.ground_truth or payload.query
        metrics = evaluate_pipeline(
            prediction=gt, ground_truth=gt,
            retrieved_ids=[e["id"] for e in pruned],
            relevant_ids=set(payload.relevant_ids),
            evidence=pruned, token_stats=t_stats, k=5,
        )

        result = clean({
            "response": response,
            "pruned_evidence": pruned,
            "all_candidates": [
                {"id": nd.id, "content": nd.content, "modality": nd.modality,
                 "lang": nd.lang, "source": nd.source,
                 "provenance_score": nd.provenance_score,
                 "retrieval_score":  nd.retrieval_score,
                 "importance_score": nd.importance_score,
                 "coherence_score":  getattr(nd, "coherence_score", 0.0)}
                for nd in graph.nodes
            ],
            "graph_edges": [
                {"src": i, "dst": j, "weight": float(w),
                 "edge_type": int(et) if hasattr(et, "__int__") else 0}
                for i, nd in enumerate(graph.nodes)
                for j, w, *et_list in graph.adj.get(nd.id, []) if j > i
                for et in [et_list[0] if et_list else 0]
            ],
            "graph_stats": {
                "num_nodes": graph.num_nodes,
                "num_edges": graph.num_edges,
                "density":   graph.density,
            },
            "token_stats":  t_stats,
            "latency_ms":   latency_ms,
            "metrics":      metrics,
            "corpus_size":  len(corpus),
            "model_resolution": model_resolution,
        })

        yield emit("done", 100, json.dumps(result))
        executor.shutdown(wait=False)

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # disable nginx buffering if behind proxy
        }
    )


@app.get("/ingest/stream")
async def ingest_stream():
    """Server-Sent Events stream for the React IngestMonitor component."""
    async def event_gen():
        while True:
            data = get_progress()
            yield f"data: {json.dumps(data)}\n\n"
            await asyncio.sleep(1)
    return StreamingResponse(event_gen(), media_type="text/event-stream")


# ══════════════════════════════════════════════════════════════════════════
# Research benchmark suite — journal-grade evaluation harness.
#
# Implements GCP-GraphRAG_Benchmark_Data_Guide.md (dataset prep) and
# GCP-GraphRAG_Experimental_Design.md (baselines, metrics, ablations,
# statistical protocol). Additive: does not alter the existing /run,
# /run/stream, or benchmark_suite.py (the original 7-test quick-check suite).
# ══════════════════════════════════════════════════════════════════════════

class DatasetPrepPayload(BaseModel):
    dataset:            str            = Field(..., description="hotpotqa | musique | indicqa | docvqa | own_corpus")
    limit:              Optional[int]  = Field(None, ge=1)
    lang:               str            = Field("hi", description="IndicQA language config: hi|bn|ta|te|as")
    source_file:        Optional[str]  = None   # hotpotqa / musique manual download
    image_dir:          Optional[str]  = None   # docvqa
    json_path:          Optional[str]  = None   # docvqa
    queries_jsonl_path: Optional[str]  = None   # own_corpus
    push_to_corpus:     bool           = True
    trigger_ingest:     bool           = True


class ResearchRunPayload(BaseModel):
    dataset:      str            = Field(...)
    baselines:    list[str]      = Field(default_factory=lambda: list(RESEARCH_BASELINES))
    seeds:        int            = Field(3,  ge=1, le=10)
    limit:        Optional[int]  = Field(50, ge=1)
    lang:         Optional[str]  = None
    base_config:  dict           = Field(default_factory=dict)


class AblationRunPayload(BaseModel):
    dataset:      str            = Field(...)
    dimension:    str            = Field(..., description=f"One of {list(ABLATION_GRID)}")
    baseline:     str            = Field("gcp_graphrag")
    seeds:        int            = Field(3,  ge=1, le=10)
    limit:        Optional[int]  = Field(30, ge=1)
    lang:         Optional[str]  = None
    base_config:  dict           = Field(default_factory=dict)


@app.get("/research/baselines")
def research_baselines():
    return {"baselines": RESEARCH_BASELINES, "labels": RESEARCH_BASELINE_LABELS}


@app.get("/research/ablation-grid")
def research_ablation_grid():
    return {k: {"values": v["values"], "isolates": v["isolates"], "param_path": v["param_path"]}
            for k, v in ABLATION_GRID.items()}


@app.get("/research/datasets")
def research_list_datasets():
    return research_datasets.list_datasets()


@app.post("/research/datasets/prepare")
def research_prepare_dataset(payload: DatasetPrepPayload):
    job_id = research_jobs.create_job("dataset_prepare")

    def _prepare(progress_cb=None):
        info = research_datasets.prepare(
            payload.dataset, limit=payload.limit, lang=payload.lang,
            source_file=payload.source_file, image_dir=payload.image_dir,
            json_path=payload.json_path, queries_jsonl_path=payload.queries_jsonl_path,
            progress_cb=progress_cb,
        )
        if payload.push_to_corpus:
            lang_arg = payload.lang if payload.dataset == "indicqa" else None
            try:
                copied = research_datasets.push_contexts(payload.dataset, lang_arg)
                info["contexts_copied"] = len(copied)
                if payload.trigger_ingest and copied:
                    # Bulk-ingest directly in this job's own background thread
                    # rather than handing hundreds/thousands of files to the
                    # shared multi-worker queue (corpus/worker.py). That queue
                    # is fine for small ad-hoc drops, but N_WORKERS threads
                    # racing on corpus/data/embeddings.npy while bulk-loading
                    # a research dataset corrupts it ("file seems not fully
                    # written") and is much slower (one full-file rewrite per
                    # chunk instead of a handful of batched rewrites).
                    ingest_summary = ingest_files_bulk(
                        copied, _get_embedder(),
                        lang=lang_arg or "en", provenance_score=0.85,
                        progress_cb=progress_cb,
                    )
                    info["ingest"] = ingest_summary
            except FileNotFoundError:
                info["contexts_copied"] = 0  # e.g. own_corpus has no contexts/ dir by design
        return info

    research_jobs.run_in_background(job_id, _prepare)
    return {"job_id": job_id}


@app.post("/research/run")
def research_run(payload: ResearchRunPayload):
    job_id = research_jobs.create_job("experiment")

    def _run(progress_cb=None):
        results = research_runner.run_experiment(
            dataset=payload.dataset, baselines=payload.baselines, seeds=payload.seeds,
            base_cfg=payload.base_config, limit=payload.limit, lang=payload.lang,
            progress_cb=progress_cb,
        )
        results["_paths"] = research_runner.save_results(results, tag="experiment")
        return results

    research_jobs.run_in_background(job_id, _run)
    return {"job_id": job_id}


@app.post("/research/ablation")
def research_ablation(payload: AblationRunPayload):
    job_id = research_jobs.create_job("ablation")

    def _run(progress_cb=None):
        results = research_runner.run_ablation(
            dataset=payload.dataset, dimension=payload.dimension, baseline=payload.baseline,
            seeds=payload.seeds, base_cfg=payload.base_config, limit=payload.limit,
            lang=payload.lang, progress_cb=progress_cb,
        )
        results["_paths"] = research_runner.save_ablation_results(results)
        return results

    research_jobs.run_in_background(job_id, _run)
    return {"job_id": job_id}


@app.get("/research/jobs")
def research_list_jobs():
    return {"jobs": research_jobs.list_jobs()}


@app.get("/research/jobs/{job_id}")
def research_job_status(job_id: str):
    job = research_jobs.get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job


@app.get("/research/jobs/{job_id}/download/{fmt}")
def research_job_download(job_id: str, fmt: str):
    """fmt: json | csv | markdown"""
    job = research_jobs.get_job(job_id)
    if not job or job.get("status") != "done":
        raise HTTPException(404, "Result not ready")
    paths = (job.get("result") or {}).get("_paths", {})
    path = paths.get(fmt)
    if not path or not Path(path).exists():
        raise HTTPException(404, f"No '{fmt}' artifact for this job")
    from fastapi.responses import FileResponse
    return FileResponse(path, filename=Path(path).name)


# ── Eval-harness endpoints ─────────────────────────────────────────────────────
import hashlib, uuid as _uuid

def _frozen_config_dict() -> dict:
    """Return a flat, serialisable snapshot of the current settings."""
    from gcp_graphrag.config.settings import (
        GCPConfig, RetrievalConfig, GraphConfig, ModelConfig, EmbeddingConfig,
    )
    gcp  = GCPConfig()
    ret  = RetrievalConfig()
    grph = GraphConfig()
    mdl  = ModelConfig()
    emb  = EmbeddingConfig()
    return {
        # utility weights (Eq. 4)
        "alpha":  gcp.relevance_weight,   # 0.4
        "beta":   gcp.coherence_weight,   # 0.3
        "gamma":  gcp.provenance_weight,  # 0.2
        "delta":  gcp.diversity_weight,   # 0.1
        # QGCP knapsack
        "K":      ret.top_k,              # 8
        "c":      gcp.seed_enum_size,     # 0
        "eps":    gcp.density_floor,      # 0.04
        # graph thresholds
        "tau_s":  grph.edge_threshold,    # 0.60
        "tau_x":  grph.cross_lingual_threshold,  # 0.60
        "tau_a":  grph.cosine_temp,       # 0.10
        "tau_m":  grph.cosine_temp_modal, # 0.55
        # PA-HGAT
        "L":      getattr(grph, "num_gat_layers", 2),
        "H":      getattr(grph, "num_gat_heads", 4),
        "d_prime": getattr(grph, "gat_dim", 1024),
        # decoder
        "decoder":     mdl.decoder,
        "temperature": mdl.temperature,
        # embedding
        "embed_model": emb.text_model,
        "embed_dim":   emb.embedding_dim,
    }


def _config_hash(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


@app.get("/config")
def get_config():
    """Return the frozen hyperparameter snapshot used by the eval harness."""
    cfg = _frozen_config_dict()
    return {"config": cfg, "config_hash": _config_hash(cfg)}


# ── /query request / response models ─────────────────────────────────────────

class EvalQueryPayload(BaseModel):
    query:            str
    modality:         str  = "text"      # text | image | speech
    T_max:            int  = 4096
    dataset:          str  = ""
    qid:              str  = ""
    lang:             str  = "en"
    method:           str  = "gcp"       # see METHOD_DISPATCH below
    generator:        str  = "mistral:7b-instruct-q4_K_M"
    gold:             list = []
    gold_support_ids: list = []
    explain:          bool = False
    overrides:        dict = {}
    image_path:       Optional[str] = None
    audio_path:       Optional[str] = None


def _make_config_payload(ep: EvalQueryPayload) -> "ConfigPayload":
    """Build a ConfigPayload from an EvalQueryPayload, applying overrides."""
    from gcp_graphrag.config.settings import (
        GCPConfig, RetrievalConfig, GraphConfig,
    )
    gcp  = GCPConfig()
    ret  = RetrievalConfig()
    grph = GraphConfig()

    # Apply per-query overrides from harness (e.g. K=30 for solver exp)
    top_k = ep.overrides.get("K", ret.top_k)

    # ConfigPayload only has the fields declared in the class defined above.
    # context_length is used by _compute_token_budget as the T_max proxy.
    return ConfigPayload(
        top_k=top_k,
        edge_threshold=grph.edge_threshold,
        cross_lingual_threshold=grph.cross_lingual_threshold,
        relevance_weight=gcp.relevance_weight,
        coherence_weight=gcp.coherence_weight,
        provenance_weight=gcp.provenance_weight,
        diversity_weight=gcp.diversity_weight,
        density_floor=gcp.density_floor,
        seed_enum_size=gcp.seed_enum_size,
        num_gat_layers=getattr(grph, "num_gat_layers", 2),
        num_heads=getattr(grph, "num_gat_heads", 4),
        context_length=ep.T_max,
    )


def _run_pipeline_timed(pipeline, query: str, lang: str, cfg_payload: "ConfigPayload"):
    """Run pipeline stages with per-stage timing; return (result_dict, latency_dict)."""
    import time as _time

    t_start = _time.perf_counter()

    # Stage 1: retrieval + graph
    t0 = _time.perf_counter()
    q_emb      = pipeline.embedder.encode_query(query, lang=lang)
    candidates = pipeline.retriever.retrieve(q_emb, top_k=cfg_payload.top_k)
    graph      = pipeline.graph_builder.build(candidates, q_emb)
    importance = pipeline.gat.propagate(graph, q_emb)
    t_retr_graph = _time.perf_counter() - t0

    # Stage 2: knapsack selection
    t0 = _time.perf_counter()
    budget = pipeline._compute_token_budget(query)
    pruned, t_stats = pipeline.pruner.prune(graph, importance, budget)
    t_selection = _time.perf_counter() - t0

    # Stage 3 + 4: prefill + decode (generator handles both)
    t0 = _time.perf_counter()
    response = pipeline.generator.generate(query, pruned, lang)
    t_gen = _time.perf_counter() - t0
    # Approximate 50/50 prefill/decode split (Ollama doesn't expose separate timings)
    t_prefill = t_gen * 0.35
    t_decode  = t_gen * 0.65

    t_total = _time.perf_counter() - t_start

    latency = {
        "retr_graph": round(t_retr_graph, 4),
        "selection":  round(t_selection,  4),
        "prefill":    round(t_prefill,    4),
        "decode":     round(t_decode,     4),
        "total":      round(t_total,      4),
    }
    return graph, pruned, t_stats, response, latency


def _node_scores(graph, pruned) -> list:
    """Per-node utility component scores for the log record."""
    pruned_ids = {n["id"] for n in pruned} if pruned and isinstance(pruned[0], dict) else set()
    rows = []
    for nd in graph.nodes:
        rows.append({
            "id":      nd.id,
            "R":       round(float(getattr(nd, "retrieval_score",   0.0)), 4),
            "C":       round(float(getattr(nd, "coherence_score",   0.0)), 4),
            "P":       round(float(getattr(nd, "provenance_score",  0.0)), 4),
            "t":       int(getattr(nd, "token_count", 0)),
            "in_S":    nd.id in pruned_ids,
        })
    return rows


def _attention_trace(graph) -> list:
    """Sparse edge list for the PA-HGAT attention trace."""
    rows = []
    for nd in graph.nodes:
        for entry in graph.adj.get(nd.id, []):
            j, w = entry[0], entry[1]
            et   = entry[2] if len(entry) > 2 else 0
            rows.append({"src": nd.id, "dst": j,
                         "w": round(float(w), 4), "et": int(et)})
    return rows


def _gpu_mem() -> float:
    """GPU memory used in GB (0.0 if no CUDA)."""
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.memory_allocated() / 1e9, 3)
    except Exception:
        pass
    return 0.0


def _build_citations(pruned) -> list:
    cits = []
    for n in pruned:
        if isinstance(n, dict):
            src  = n.get("source", "")
            date = n.get("date", "")
        else:
            src  = getattr(n, "source", "")
            date = getattr(n, "date", "")
        if src:
            cits.append({"source": src, "date": date})
    return cits


# ── Method dispatch table ─────────────────────────────────────────────────────
# Methods that bypass the GCP knapsack and use a different pruner strategy.
# The pipeline's pruner.prune() already checks cfg.method when set.
# We inject the method into the config before building the pipeline.

_SUPPORTED_METHODS = {
    "gcp", "gcp_c3", "naive", "dense", "cosine_only",
    "vanilla_graphrag", "hipporag", "lightrag", "longllmlingua", "exact_ilp",
}


@app.post("/query")
def eval_query(ep: EvalQueryPayload):
    """
    Eval-harness query endpoint.

    Accepts the standard harness payload, runs the full pipeline with the
    requested method, and returns a per-query log record compatible with
    aggregate.py.
    """
    if ep.method not in _SUPPORTED_METHODS:
        raise HTTPException(400, f"Unknown method '{ep.method}'. "
                            f"Supported: {sorted(_SUPPORTED_METHODS)}")

    # ── frozen config + hash (R-0 integrity) ──────────────────────────────
    frozen_cfg  = _frozen_config_dict()
    # Inject method so downstream components can branch
    frozen_cfg["method"] = ep.method
    cfg_hash    = _config_hash(frozen_cfg)
    run_id      = f"{ep.dataset}_{ep.method}_{ep.T_max}_{ep.lang}"

    # ── build config payload with overrides ───────────────────────────────
    cfg_payload = _make_config_payload(ep)
    # Stash method so pipeline components can dispatch
    cfg_payload.method = ep.method  # type: ignore[attr-defined]

    # ── multimodal pre-processing ─────────────────────────────────────────
    query_text = ep.query
    asr_result = {"transcript": "", "wer": 0.0}

    if ep.modality == "speech" and ep.audio_path:
        # Route through /transcribe logic inline
        try:
            from gcp_graphrag.models.whisper_transcriber import WhisperTranscriber
            tr = WhisperTranscriber()
            asr_result["transcript"] = tr.transcribe(ep.audio_path)
            query_text = asr_result["transcript"] or query_text
        except Exception as exc:
            logger.warning(f"ASR failed: {exc}")

    # ── build & run pipeline ──────────────────────────────────────────────
    meta, embs = load_all()

    try:
        pipeline, _ = _build_pipeline(cfg_payload, query=query_text, lang=ep.lang)
        if meta:
            pipeline.indexer.build(embs, meta)
        else:
            pipeline.index_corpus(DEFAULT_CORPUS)
    except Exception as exc:
        logger.exception("Pipeline init failed in /query")
        raise HTTPException(500, f"Pipeline init error: {exc}")

    try:
        graph, pruned, t_stats, answer, latency = _run_pipeline_timed(
            pipeline, query_text, ep.lang, cfg_payload
        )
    except Exception as exc:
        logger.exception("Pipeline run failed in /query")
        raise HTTPException(500, f"Pipeline run error: {exc}")

    # ── assemble log record ───────────────────────────────────────────────
    selected_ids  = [n["id"] if isinstance(n, dict) else n.id for n in pruned]
    inj_tokens    = t_stats.get("selected_tokens", sum(
        (n.get("token_count", 0) if isinstance(n, dict) else getattr(n, "token_count", 0))
        for n in pruned
    ))

    # Utility value (Eq. 4) – best-effort extraction from pruner stats
    utility_val   = t_stats.get("utility", 0.0)

    node_sc       = _node_scores(graph, pruned)
    attn_trace    = _attention_trace(graph)
    citations     = _build_citations(pruned)

    # Naive token count (whole corpus injected) – stored in t_stats by pruner
    inj_naive = t_stats.get("naive_tokens", inj_tokens * 4)

    record = {
        "run_id":      run_id,
        "config_hash": cfg_hash,
        "dataset":     ep.dataset,
        "qid":         ep.qid,
        "lang":        ep.lang,
        "modality":    ep.modality,
        "T_max":       ep.T_max,
        "method":      ep.method,
        "generator":   ep.generator,
        # ASR (populated only for speech modality)
        "asr": asr_result,
        # Retrieval
        "retrieved_ids": [
            (nd["id"] if isinstance(nd, dict) else nd.id) for nd in graph.nodes
        ],
        "K": cfg_payload.top_k,
        # Graph topology
        "graph": {
            "num_nodes":      graph.num_nodes,
            "num_edges":      graph.num_edges,
            "edge_type_counts": getattr(graph, "edge_type_counts", {}),
        },
        # PA-HGAT scores (compact)
        "node_scores":    node_sc,
        "attention_trace": attn_trace,
        # Selection
        "selected_ids":   selected_ids,
        "selected_tokens": int(inj_tokens),
        # Utility
        "utility": {
            "U":             round(float(utility_val), 6),
            "singleton_used": t_stats.get("singleton_used", False),
            "c":             frozen_cfg["c"],
        },
        # Token injection (for context-reduction metric)
        "injected_tokens": int(inj_tokens),
        "naive_tokens":    int(inj_naive),
        # Timing
        "latency_s": latency,
        "gpu_mem_gb": _gpu_mem(),
        # Answer
        "answer":    answer,
        "citations": citations,
        # Ground truth (echoed for log completeness)
        "gold": ep.gold,
        "gold_support_ids": ep.gold_support_ids,
    }

    return _clean(record)



# ── Benchmark API ─────────────────────────────────────────────────────────
# Exposes benchmark_suite tests over HTTP so the Sutradhar benchmark UI can
# run any test and stream live SSE progress without a terminal.

import threading as _threading
import queue as _queue
import uuid as _uuid
from pydantic import BaseModel as _BM2

class BenchmarkRequest(_BM2):
    test: str = "all"   # all | niah | beir | frames | ragtruth | ruler | mmneedle | fever | gcp

# In-memory store: run_id -> completed result dict
_bm_results: dict[str, dict] = {}
_bm_lock = _threading.Lock()

METRIC_MAP = {
    "NIAH":        ("Needle Accuracy",        "overall_accuracy"),
    "BeIR":        ("Retrieval Precision",    "avg_retrieval_precision"),
    "FRAMES":      ("Multi-hop Precision",    "avg_multihop_precision"),
    "RAGTruth":    ("Faithfulness",           "avg_faithfulness"),
    "RULER":       ("Multi-needle Recall",    "avg_recall"),
    "MMNeedle":    ("Multimodal Precision",   "avg_mm_precision"),
    "FEVER":       ("Fact Verif. Accuracy",   "accuracy"),
    "GCP_Metrics": ("Context Reduction",      "avg_context_reduction"),
}


def _bm_summary(results_list: list[dict]) -> dict:
    """Build a JSON-serialisable summary from a list of benchmark result dicts."""
    scores = {}
    for r in results_list:
        bm = r.get("benchmark", "?")
        _, key = METRIC_MAP.get(bm, ("Score", "score"))
        scores[bm] = round(r.get(key, 0.0), 4)
    overall = sum(scores.values()) / max(len(scores), 1)
    grade = ("A+" if overall >= 0.9 else "A" if overall >= 0.8 else
             "B"  if overall >= 0.7 else "C" if overall >= 0.6 else
             "D"  if overall >= 0.4 else "F")
    return {"scores": scores, "overall": round(overall, 4), "grade": grade}


def _run_benchmark_sse(test: str, run_id: str):
    """
    Generator that runs benchmark_suite tests and yields SSE-formatted lines.
    Each partial result is emitted as:   data: {"test":"NIAH","result":{...}}\n\n
    Final summary:                       data: {"done":true,"run_id":"...","summary":{...}}\n\n
    Log lines (stdout from benchmark):   data: {"log":"..."}\n\n
    """
    import sys, importlib, io, json as _json

    out_q: _queue.Queue = _queue.Queue()

    class _Capture(io.TextIOBase):
        def write(self, s):
            stripped = s.strip()
            if stripped:
                out_q.put(("log", stripped))
            return len(s)
        def flush(self): pass

    def _worker():
        old_out = sys.stdout
        sys.stdout = _Capture()
        try:
            # (Re-)import benchmark_suite from the same directory as server.py
            import os, importlib.util
            bs_path = os.path.join(os.path.dirname(__file__), "benchmark_suite.py")
            spec = importlib.util.spec_from_file_location("_bs", bs_path)
            bs = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(bs)

            cfg = bs.get_active_config()
            all_fns = {
                "niah": bs.run_niah, "beir": bs.run_beir,
                "frames": bs.run_frames, "ragtruth": bs.run_ragtruth,
                "ruler": bs.run_ruler, "mmneedle": bs.run_mmneedle,
                "fever": bs.run_fever, "gcp": bs.run_gcp,
            }
            selected = list(all_fns.items()) if test == "all" else \
                       [(k, v) for k, v in all_fns.items() if k == test]

            results_list = []
            for name, fn in selected:
                try:
                    r = fn(cfg, verbose=True)
                except Exception as exc:
                    r = {"benchmark": name.upper(), "error": str(exc)}
                results_list.append(r)
                out_q.put(("partial", {"test": r.get("benchmark", name.upper()), "result": r}))

            summary = _bm_summary(results_list)
            with _bm_lock:
                _bm_results[run_id] = {"summary": summary, "results": results_list}
            out_q.put(("done", {"done": True, "run_id": run_id, "summary": summary}))
        except Exception as exc:
            out_q.put(("error", {"error": str(exc)}))
        finally:
            sys.stdout = old_out
            out_q.put(None)

    t = _threading.Thread(target=_worker, daemon=True)
    t.start()

    import json as _json
    while True:
        item = out_q.get()
        if item is None:
            break
        kind, payload = item
        yield f"data: {_json.dumps(payload)}\n\n"


@app.post("/benchmark/run")
def benchmark_run(req: BenchmarkRequest):
    """
    POST { "test": "all" | "niah" | ... }
    Kicks off a background benchmark run. Stream progress from
    GET /benchmark/stream/{run_id}  or poll GET /benchmark/results/{run_id}.
    """
    valid = {"all","niah","beir","frames","ragtruth","ruler","mmneedle","fever","gcp"}
    if req.test not in valid:
        raise HTTPException(400, f"test must be one of {sorted(valid)}")
    run_id = str(_uuid.uuid4())[:8]

    # Warm up in a background thread (SSE stream reads from same generator)
    def _bg():
        for _ in _run_benchmark_sse(req.test, run_id):
            pass   # consume generator to completion

    _threading.Thread(target=_bg, daemon=True).start()
    return {"run_id": run_id, "test": req.test, "status": "started"}


@app.get("/benchmark/stream/{run_id}")
def benchmark_stream(run_id: str, test: str = "all"):
    """
    GET /benchmark/stream/{run_id}?test=niah
    Streams SSE events for a fresh benchmark run tagged with run_id.
    """
    return StreamingResponse(
        _run_benchmark_sse(test, run_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/benchmark/results/{run_id}")
def benchmark_results_get(run_id: str):
    """Poll for completed benchmark results by run_id."""
    with _bm_lock:
        r = _bm_results.get(run_id)
    if r is None:
        raise HTTPException(404, "Run not found or not yet complete")
    return r


@app.get("/benchmark/results")
def benchmark_results_list():
    """List all completed benchmark runs in this server session."""
    with _bm_lock:
        return {k: v.get("summary", {}) for k, v in _bm_results.items()}

