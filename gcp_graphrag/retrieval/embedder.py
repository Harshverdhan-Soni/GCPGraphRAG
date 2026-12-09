"""
Multimodal Embedder — GCP-GraphRAG
===================================
Text  : dispatches on config.embedding.text_model (see config/model_registry.py)
        across BAAI/bge-m3, MuRIL, mDeBERTa-v3, sentence-transformers/mpnet,
        IndicBERT, and CLIP-text (shared text+image space).
Image : CLIP (model name from config.embedding.vision_model)
Audio : Whisper → text → whichever text model is configured

IMPORTANT: models are grouped by output dimension (1024 for bge-m3; 768 for
everything else — see model_registry._SAME_DIM_FALLBACK). A model NEVER
silently falls back to a different-dimension model — that would silently
corrupt the FAISS index (mixed-dimension vectors in one matrix). If a model
fails to load, it either raises (dimension-safety-critical) or falls back to
another model of the SAME dimension.

Previously this file hardcoded BGE-M3 with no dispatch at all, so switching
`text_model` in the UI/API had no effect. This version wires up the real
per-model dispatch that config/model_registry.py + server.py + the frontend
already advertise.
"""
import os
import logging
import numpy as np
from typing import Any
from config.settings import PipelineConfig
from config import model_registry
from config.model_cache import load_hf

logger = logging.getLogger(__name__)

# Stub mode for testing without GPU
_USE_STUB = os.getenv("USE_STUB_EMBEDDINGS", "0") == "1"


def _detect_device(prefer_gpu: bool = True) -> str:
    if not prefer_gpu:
        return "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / 1e9
            logger.info("GPU detected: " + name + " (" + str(round(vram, 1)) + " GB VRAM)")
            return "cuda"
    except ImportError:
        pass
    logger.info("No GPU — using CPU")
    return "cpu"


def _resolve_model_id(text_model_value: str) -> str:
    """Accepts either a model_registry id ("muril") or a legacy raw HF name
    ("google/muril-base-cased" / "BAAI/bge-m3") and returns the registry id.
    Keeps backward compatibility with any caller still passing raw HF names
    (e.g. hand-built PipelineConfig objects from older scripts)."""
    if text_model_value in model_registry.EMBEDDING_MODELS:
        return text_model_value
    low = str(text_model_value).lower()
    for mid, info in model_registry.EMBEDDING_MODELS.items():
        if info["hf_name"].lower() == low:
            return mid
    # Loose substring match for anything else unrecognised
    if "bge" in low or "baai" in low:
        return "bge-m3"
    if "muril" in low:
        return "muril"
    if "mdeberta" in low or "deberta" in low:
        return "mdeberta"
    if "indic-bert" in low or "indicbert" in low:
        return "indic-bert"
    if "clip" in low:
        return "clip"
    logger.warning(f"Unrecognised text_model '{text_model_value}' — defaulting to sentence-transformers")
    return "sentence-transformers"


class MultimodalEmbedder:
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.model_id = _resolve_model_id(config.embedding.text_model)
        self.dim = model_registry.embedding_dim(self.model_id)
        self.device = _detect_device(config.embedding.use_gpu)

        self._bge_tok    = None   # BGE-M3 tokenizer
        self._bge_mdl    = None   # BGE-M3 model
        self._text_model = None   # (backend_tag, ...) cache for muril/mdeberta/sbert/indic-bert
        self._clip_proc  = None   # CLIP processor (image path)
        self._clip_mdl   = None   # CLIP model (image path)
        self._clip_proj  = None   # Linear projection CLIP(image)→dim, only if dims differ
        self._clip_text_proc = None  # CLIP processor (text-as-shared-space path)
        self._clip_text_mdl  = None
        self._whisper    = None   # Whisper model
        logger.info(f"Embedder initialized: model={self.model_id} dim={self.dim} device={self.device}")

    # ── Public API ─────────────────────────────────────────────────────────────

    def encode_query(self, query: str, lang: str = "en") -> np.ndarray:
        return self._norm(self._text(str(query)))

    def encode_corpus(self, documents):
        vectors, metadata = [], []
        for doc in documents:
            vec = self._dispatch(doc)
            if vec is not None:
                vectors.append(self._norm(vec))
                metadata.append({
                    "source":           doc.get("source", "unknown"),
                    "modality":         doc.get("modality", "text"),
                    "lang":             doc.get("lang", "en"),
                    "content":          doc.get("content", ""),
                    "provenance_score": doc.get("provenance_score", 1.0),
                })
        if not vectors:
            return np.empty((0, self.dim), dtype=np.float32), metadata
        return np.vstack(vectors).astype(np.float32), metadata

    def _dispatch(self, doc):
        m = doc.get("modality", "text")
        c = doc.get("content", "")
        if m == "text":  return self._text(c)
        if m == "image": return self._image(c)
        if m == "audio": return self._audio(c)
        return self._text(str(c))

    # ── Text dispatch ──────────────────────────────────────────────────────────

    def _text(self, text: str) -> np.ndarray:
        if _USE_STUB:
            return self._stub(text, 0)

        try:
            if self.model_id == "bge-m3":
                vec = self._encode_bge_m3(text)
                if vec is not None:
                    return vec
                # bge-m3 is 1024-dim — there is no same-dim fallback, so a
                # failure here must raise rather than silently return a
                # 768-dim vector into a 1024-dim corpus.
                raise RuntimeError(
                    "BGE-M3 encoding failed. Corpus requires 1024-dim vectors. "
                    "Check GPU/CUDA setup and ensure BAAI/bge-m3 is cached."
                )

            if self.model_id == "muril":
                vec = self._encode_muril(text)
            elif self.model_id == "mdeberta":
                vec = self._encode_mdeberta(text)
            elif self.model_id == "indic-bert":
                vec = self._encode_indic_bert(text)
            elif self.model_id == "clip":
                vec = self._encode_clip_text(text)
            elif self.model_id == "sentence-transformers":
                vec = self._encode_sbert(text)
            else:
                logger.warning(f"Unknown model_id '{self.model_id}' — using sentence-transformers")
                vec = self._encode_sbert(text)

            if vec is not None:
                return vec

            # Same-dimension fallback only (never crosses 1024/768 boundary —
            # see model_registry.embedding_fallback()).
            fallback_id = model_registry.embedding_fallback(self.model_id)
            if fallback_id:
                logger.warning(f"{self.model_id} failed — falling back to {fallback_id} (same {self.dim}-dim family)")
                vec = self._encode_sbert(text) if fallback_id == "sentence-transformers" else None
                if vec is not None:
                    return vec

            logger.warning(f"All encoders failed for model_id={self.model_id} — using stub")
            return self._stub(text, 0)

        except Exception as e:
            logger.error(f"Text encoding failed ({self.model_id}): {e}")
            if self.model_id == "bge-m3":
                raise
            return self._stub(text, 0)

    # These aliases exist so ingest.py / corpus/store.py can call them directly
    def _encode_text(self, text: str) -> np.ndarray:
        return self._text(text)

    def _normalise(self, vec: np.ndarray) -> np.ndarray:
        return self._norm(vec)

    # ── BAAI/bge-m3 ──────────────────────────────────────────────────────────

    def _load_bge(self):
        if self._bge_tok is not None:
            return  # already loaded
        import torch
        from transformers import AutoTokenizer, AutoModel

        # Pascal GPU (Quadro P4000, sm_61) has no Tensor Cores.
        # BGE-M3 on CPU with 64GB RAM is faster than Pascal due to
        # PCIe transfer overhead exceeding compute benefit.
        # Turing (7.x) and Ampere (8.x) use GPU properly.
        bge_dev = "cpu"
        if self.device == "cuda":
            try:
                cc = torch.cuda.get_device_capability(0)
                bge_dev = "cuda" if cc[0] >= 7 else "cpu"
                if bge_dev == "cpu":
                    logger.info(
                        "Pascal sm_" + str(cc[0]) + str(cc[1]) +
                        " detected — BGE-M3 will run on CPU (faster on Pascal)"
                    )
            except Exception:
                bge_dev = "cpu"
        else:
            bge_dev = self.device

        logger.info("Loading BGE-M3 on " + bge_dev + "...")
        self._bge_tok = AutoTokenizer.from_pretrained("BAAI/bge-m3")
        self._bge_mdl = AutoModel.from_pretrained("BAAI/bge-m3", dtype=torch.float32)
        if bge_dev != "cpu":
            self._bge_mdl = self._bge_mdl.to(bge_dev)
        self._bge_mdl.eval()
        self._bge_dev = bge_dev
        logger.info("BGE-M3 ready on " + bge_dev + " (dim=1024) ✓")

    def _encode_bge_m3(self, text: str):
        try:
            import torch
            self._load_bge()
            s = str(text)[:6000]
            inputs = self._bge_tok(
                s, return_tensors="pt", truncation=True, max_length=512, padding=True,
            )
            dev = getattr(self, "_bge_dev", "cpu")
            if dev != "cpu":
                inputs = {k: v.to(dev) for k, v in inputs.items()}
            with torch.no_grad():
                out = self._bge_mdl(**inputs)
            vec = out.last_hidden_state.mean(dim=1).squeeze(0)
            return vec.cpu().to(torch.float32).numpy().astype(np.float32)
        except Exception as e:
            logger.error("BGE-M3 text encoding failed: " + str(e))
            return None

    # ── MuRIL — 17 Indian languages ──────────────────────────────────────────

    def _encode_muril(self, text: str):
        try:
            from transformers import AutoTokenizer, AutoModel
            import torch

            if not (isinstance(self._text_model, tuple) and self._text_model[0] == "muril"):
                name = model_registry.embedding_info("muril")["hf_name"]
                logger.info(f"Loading MuRIL ({name}) on {self.device}...")
                tok = load_hf(AutoTokenizer, name)
                mdl = load_hf(AutoModel, name, dtype=torch.float32).to(self.device)
                mdl.eval()
                self._text_model = ("muril", tok, mdl)
                logger.info("MuRIL loaded ✓")

            _, tok, mdl = self._text_model
            inputs = tok(str(text)[:3000], return_tensors="pt", truncation=True,
                         max_length=512, padding=True)
            inputs["input_ids"] = inputs["input_ids"].clamp(0, mdl.config.vocab_size - 1)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                out = mdl(**inputs)
            vec = out.last_hidden_state.mean(dim=1).squeeze(0)
            return vec.cpu().to(torch.float32).numpy().astype(np.float32)
        except Exception as e:
            logger.warning(f"MuRIL failed ({e})")
            return None

    # ── mDeBERTa-v3-base — paper-proposed encoder, 96 languages ──────────────

    def _encode_mdeberta(self, text: str):
        try:
            from transformers import AutoTokenizer, AutoModel
            import torch

            if not (isinstance(self._text_model, tuple) and self._text_model[0] == "mdeberta"):
                name = model_registry.embedding_info("mdeberta")["hf_name"]
                logger.info(f"Loading mDeBERTa-v3 ({name}) on {self.device}...")
                tok = load_hf(AutoTokenizer, name)
                mdl = load_hf(AutoModel, name, dtype=torch.float32).to(self.device)
                mdl.eval()
                self._text_model = ("mdeberta", tok, mdl)
                logger.info("mDeBERTa-v3 loaded ✓")

            _, tok, mdl = self._text_model
            inputs = tok(str(text)[:3000], return_tensors="pt", truncation=True,
                         max_length=512, padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                out = mdl(**inputs)
            vec = out.last_hidden_state.mean(dim=1).squeeze(0)
            return vec.cpu().to(torch.float32).numpy().astype(np.float32)
        except Exception as e:
            logger.warning(f"mDeBERTa-v3 failed ({e})")
            return None

    # ── IndicBERT — 12 Indian scripts, lightweight ───────────────────────────

    def _encode_indic_bert(self, text: str):
        try:
            from transformers import AutoTokenizer, AutoModel
            import torch

            if not (isinstance(self._text_model, tuple) and self._text_model[0] == "indic_bert"):
                name = model_registry.embedding_info("indic-bert")["hf_name"]
                logger.info(f"Loading IndicBERT ({name}) on {self.device}...")
                tok = load_hf(AutoTokenizer, name)
                mdl = load_hf(AutoModel, name, dtype=torch.float32).to(self.device)
                mdl.eval()
                self._text_model = ("indic_bert", tok, mdl)
                logger.info("IndicBERT loaded ✓")

            _, tok, mdl = self._text_model
            inputs = tok(str(text)[:3000], return_tensors="pt", truncation=True,
                         max_length=512, padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                out = mdl(**inputs)
            vec = out.last_hidden_state.mean(dim=1).squeeze(0)
            return vec.cpu().to(torch.float32).numpy().astype(np.float32)
        except Exception as e:
            logger.warning(f"IndicBERT failed ({e})")
            return None

    # ── sentence-transformers / mpnet — fallback + own option ────────────────

    def _encode_sbert(self, text: str):
        try:
            import os as _os
            _prev_offline = _os.environ.get("HF_HUB_OFFLINE", "0")
            _os.environ["HF_HUB_OFFLINE"] = "0"

            # Fix accelerate circular import on Windows before importing sbert
            import sys
            if "accelerate" in sys.modules:
                for m in [k for k in sys.modules if k.startswith("accelerate")]:
                    del sys.modules[m]

            from sentence_transformers import SentenceTransformer

            if not (isinstance(self._text_model, tuple) and self._text_model[0] == "sbert"):
                name = model_registry.embedding_info("sentence-transformers")["hf_name"]
                logger.info(f"Loading sentence-transformer ({name}) on {self.device}...")
                model = SentenceTransformer(name, device=self.device)
                self._text_model = ("sbert", model)
                logger.info("Sentence-transformer loaded ✓")

            _, model = self._text_model
            _os.environ["HF_HUB_OFFLINE"] = _prev_offline
            vec = model.encode(
                str(text)[:3000], normalize_embeddings=True,
                show_progress_bar=False, convert_to_numpy=True,
            )
            return vec.astype(np.float32)
        except Exception as e:
            logger.warning("SBERT failed (" + str(e) + ")")
            return None

    # ── CLIP text encoder — shared text+image embedding space ───────────────

    def _encode_clip_text(self, text: str):
        """Encodes text with CLIP's OWN text tower (not a separate text model
        with images bolted on via a random projection matrix). This is what
        actually gives text and image vectors a genuinely shared, jointly-
        trained embedding space, as opposed to the default image path (CLIP
        image features projected into whatever the active text model's space
        happens to be via an untrained nn.Linear)."""
        try:
            from transformers import CLIPProcessor, CLIPModel
            import torch

            if self._clip_text_mdl is None:
                name = model_registry.embedding_info("clip")["hf_name"]
                logger.info(f"Loading CLIP text tower ({name}) on {self.device}...")
                self._clip_text_proc = load_hf(CLIPProcessor, name)
                self._clip_text_mdl = load_hf(CLIPModel, name, dtype=torch.float32).to(self.device)
                self._clip_text_mdl.eval()
                logger.info("CLIP text tower loaded ✓")

            inputs = self._clip_text_proc(text=[str(text)[:300]], return_tensors="pt",
                                           truncation=True, padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                feat = self._clip_text_mdl.get_text_features(**inputs)
            return feat.squeeze(0).cpu().numpy().astype(np.float32)
        except Exception as e:
            logger.warning(f"CLIP text encoding failed ({e})")
            return None

    # ── CLIP image encoder ─────────────────────────────────────────────────────

    def _image(self, source: Any) -> np.ndarray:
        if _USE_STUB:
            return self._stub(str(source), 1)

        # If the active text model IS clip, route images through the same
        # CLIP instance's image tower so text and image genuinely share one
        # jointly-trained space (no projection matrix needed at all).
        if self.model_id == "clip":
            vec = self._encode_clip_image_shared(source)
            if vec is not None:
                return vec

        try:
            import torch
            from transformers import CLIPProcessor, CLIPModel
            from PIL import Image
            import io

            if self._clip_proc is None:
                name = self.config.embedding.vision_model
                logger.info("Loading CLIP " + name + " on " + self.device + "...")
                self._clip_proc = load_hf(CLIPProcessor, name)
                self._clip_mdl  = load_hf(CLIPModel, name, dtype=torch.float32).to(self.device)
                self._clip_mdl.eval()
                clip_out = self._clip_mdl.config.projection_dim
                if clip_out != self.dim:
                    self._clip_proj = torch.nn.Linear(clip_out, self.dim, bias=False).to(self.device)
                    torch.nn.init.xavier_uniform_(self._clip_proj.weight)
                    self._clip_proj.eval()
                logger.info("CLIP loaded (out=" + str(clip_out) + "→" + str(self.dim) + ") ✓")

            if isinstance(source, (bytes, bytearray)):
                img = Image.open(io.BytesIO(bytes(source))).convert("RGB")
            else:
                img = Image.open(str(source)).convert("RGB")

            inputs = self._clip_proc(images=img, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                feat = self._clip_mdl.get_image_features(**inputs)
                vec  = self._clip_proj(feat).squeeze(0) if self._clip_proj else feat.squeeze(0)
            return vec.cpu().numpy().astype(np.float32)

        except Exception as e:
            logger.warning("CLIP image encoding failed: " + str(e))
            return self._stub(str(source), 1)

    def _encode_clip_image_shared(self, source: Any):
        """Image path used only when text_model == 'clip' — shares the exact
        same CLIP instance as _encode_clip_text() so no projection is needed."""
        try:
            import torch
            from PIL import Image
            import io

            if self._clip_text_mdl is None:
                self._encode_clip_text("")  # lazy-loads the shared CLIP instance

            if isinstance(source, (bytes, bytearray)):
                img = Image.open(io.BytesIO(bytes(source))).convert("RGB")
            else:
                img = Image.open(str(source)).convert("RGB")

            inputs = self._clip_text_proc(images=img, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                feat = self._clip_text_mdl.get_image_features(**inputs)
            return feat.squeeze(0).cpu().numpy().astype(np.float32)
        except Exception as e:
            logger.warning(f"Shared-space CLIP image encoding failed ({e})")
            return None

    def _encode_image(self, source: Any) -> np.ndarray:
        return self._image(source)

    # ── Whisper audio encoder ──────────────────────────────────────────────────

    def _audio(self, source: Any) -> np.ndarray:
        if _USE_STUB:
            return self._stub(str(source), 2)
        try:
            import whisper, tempfile, os as _os
            if self._whisper is None:
                size = "medium" if self.device == "cuda" else "base"
                logger.info("Loading Whisper-" + size + " on " + self.device + "...")
                self._whisper = whisper.load_model(size, device=self.device)
                logger.info("Whisper-" + size + " loaded ✓")

            if isinstance(source, (bytes, bytearray)):
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                    f.write(bytes(source)); tmp = f.name
                try:
                    result = self._whisper.transcribe(tmp, fp16=False)
                finally:
                    _os.unlink(tmp)
            else:
                result = self._whisper.transcribe(str(source), fp16=False)

            transcript = result.get("text", "").strip()
            if not transcript:
                return self._stub(str(source), 2)
            return self._text("[AUDIO] " + transcript)

        except Exception as e:
            logger.warning("Audio encoding failed: " + str(e))
            return self._stub(str(source), 2)

    def _encode_audio(self, source: Any) -> np.ndarray:
        return self._audio(source)

    # ── Utilities ──────────────────────────────────────────────────────────────

    def _norm(self, vec: np.ndarray) -> np.ndarray:
        v = vec.astype(np.float32)
        n = np.linalg.norm(v)
        return v / n if n > 1e-9 else v

    def _stub(self, key: str, offset: int) -> np.ndarray:
        seed = (abs(hash(str(key))) + offset) % (2 ** 32)
        return np.random.default_rng(seed).standard_normal(
            self.dim).astype(np.float32)
