"""
Multimodal Embedder — optimised for 64GB RAM + 8GB GPU.

Text    : BAAI/bge-m3  (SOTA, 100+ langs, 1024-dim, GPU-accelerated)
Fallback: paraphrase-multilingual-mpnet-base-v2 (reliable, 768-dim)
Image   : CLIP ViT-L/14 (best CLIP, 768-dim)
Audio   : Whisper-large-v3 → bge-m3

Device selection: auto-detects CUDA; falls back to CPU gracefully.
"""
import os
import re
import logging
from typing import Any
import numpy as np
from config.settings import PipelineConfig

logger = logging.getLogger(__name__)

_USE_STUB = os.getenv("USE_STUB_EMBEDDINGS", "0") == "1"
_CLIP_DIM = 512   # ViT-B/32 output dim (default); ViT-L/14 = 768

# Indian script detection
_INDIAN_SCRIPT_RE = re.compile(
    r"[\u0900-\u097F\u0980-\u09FF\u0A00-\u0A7F\u0A80-\u0AFF"
    r"\u0B00-\u0B7F\u0B80-\u0BFF\u0C00-\u0C7F\u0C80-\u0CFF"
    r"\u0D00-\u0D7F\u0600-\u06FF]"
)


def _get_device(prefer_gpu: bool = True) -> str:
    """Auto-detect best available device."""
    if not prefer_gpu:
        return "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / 1e9
            logger.info(f"GPU detected: {gpu_name} ({vram:.1f} GB VRAM)")
            return "cuda"
    except ImportError:
        pass
    logger.info("No GPU found — using CPU")
    return "cpu"


class MultimodalEmbedder:
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.dim    = config.embedding.embedding_dim
        self.device = _get_device(config.embedding.use_gpu)
        self._text_model   = None
        self._vision_model = None
        self._audio_model  = None
        logger.info(f"Embedder initialized on device: {self.device}")

    # ── Public API ────────────────────────────────────────────────────

    def encode_query(self, query: str, lang: str = "en") -> np.ndarray:
        return self._normalise(self._encode_text(str(query)))

    def encode_corpus(self, documents):
        vectors, metadata = [], []
        for doc in documents:
            vec = self._encode_document(doc)
            if vec is not None:
                vectors.append(self._normalise(vec))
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

    # ── Dispatch ──────────────────────────────────────────────────────

    def _encode_document(self, doc):
        m = doc.get("modality", "text")
        if m == "text":  return self._encode_text(doc.get("content", ""))
        if m == "image": return self._encode_image(doc.get("content", ""))
        if m == "audio": return self._encode_audio(doc.get("content", ""))
        return None

    # ── Text: BGE-M3 primary → mpnet fallback ─────────────────────────

    def _encode_text(self, text: str) -> np.ndarray:
        if _USE_STUB:
            return self._stub(text, 0)

        model_name = self.config.embedding.text_model.lower()

        if "bge" in model_name or "baai" in model_name:
            # BGE-M3 configured — ONLY use BGE-M3, no dim-mismatch fallback
            vec = self._encode_bge_m3(text)
            if vec is not None:
                return vec
            raise RuntimeError(
                "BGE-M3 encoding failed. Corpus requires 1024-dim vectors. "
                "Check GPU/CUDA setup and ensure BAAI/bge-m3 is cached."
            )

        elif "muril" in model_name:
            vec = self._encode_muril(text)
            if vec is not None:
                return vec
            # MuRIL failed — fall back to SBERT (same 768-dim)
            logger.warning("MuRIL unavailable — falling back to sentence-transformers")
            vec = self._encode_sbert(text)

        elif "paraphrase" in model_name or "sentence" in model_name or "mpnet" in model_name:
            vec = self._encode_sbert(text)

        elif "mdeberta" in model_name or "deberta" in model_name:
            vec = self._encode_muril(text)

        else:
            logger.warning("Unknown model '" + model_name + "' — trying sentence-transformers")
            vec = self._encode_sbert(text)

        if vec is not None:
            return vec

        logger.warning("All encoders failed — using stub")
        return self._stub(text, 0)

    def _encode_bge_m3(self, text: str):
        """
        BAAI/bge-m3 — SOTA multilingual, 1024-dim, GPU-accelerated.
        Uses direct transformers loading (safetensors) — no FlagEmbedding needed.
        Works on Pascal GPUs (P4000) with torch 2.6+cu124.
        """
        try:
            # Ensure transformers is fully loaded before importing submodules
            import transformers as _tr
            from transformers import AutoTokenizer, AutoModel
            import torch

            if self._text_model is None or not isinstance(self._text_model, tuple) or self._text_model[0] != "bge":
                logger.info("Loading BGE-M3 via transformers (safetensors)...")
                tok = AutoTokenizer.from_pretrained("BAAI/bge-m3")
                mdl = AutoModel.from_pretrained("BAAI/bge-m3", dtype=torch.float32)
                mdl = mdl.to(self.device)
                mdl.eval()
                self._text_model = ("bge", tok, mdl)
                logger.info("BGE-M3 loaded on " + self.device + " ✓")

            _, tok, mdl = self._text_model
            text_str = str(text)[:6000]  # safe limit for 8GB VRAM

            inputs = tok(
                text_str,
                return_tensors="pt",
                truncation=True,
                max_length=min(self.config.embedding.max_seq_length, 512),
                padding=True,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                out = mdl(**inputs)

            vec = out.last_hidden_state.mean(dim=1).squeeze(0)
            return vec.cpu().to(torch.float32).numpy().astype(np.float32)

        except Exception as e:
            logger.warning("BGE-M3 failed: " + str(e))
            return None   # caller handles — do NOT fall back to 768-dim SBERT

    def _encode_muril(self, text: str):
        """MuRIL — 17 Indian languages."""
        try:
            from transformers import AutoTokenizer, AutoModel
            import torch

            if self._text_model is None or not isinstance(self._text_model, tuple) or self._text_model[0] != "muril":
                name = "google/muril-base-cased"
                logger.info(f"Loading MuRIL on {self.device}...")
                tok = AutoTokenizer.from_pretrained(name)
                mdl = AutoModel.from_pretrained(name, torch_dtype=torch.float32)
                mdl = mdl.to(self.device)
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

    def _encode_sbert(self, text: str):
        """sentence-transformers — fallback encoder."""
        try:
            import os as _os
            # Force online mode for this load so cached model resolves correctly
            _prev_offline = _os.environ.get("HF_HUB_OFFLINE", "0")
            _os.environ["HF_HUB_OFFLINE"] = "0"

            # Fix accelerate circular import on Windows before importing sbert
            import sys
            if "accelerate" in sys.modules:
                # Clear partial accelerate import to avoid circular import crash
                mods_to_del = [k for k in sys.modules
                               if k.startswith("accelerate")]
                for m in mods_to_del:
                    del sys.modules[m]

            from sentence_transformers import SentenceTransformer

            if (self._text_model is None
                    or not isinstance(self._text_model, tuple)
                    or self._text_model[0] != "sbert"):
                name = "paraphrase-multilingual-mpnet-base-v2"
                logger.info("Loading sentence-transformer on " + self.device + "...")
                model = SentenceTransformer(name, device=self.device)
                self._text_model = ("sbert", model)
                logger.info("Sentence-transformer loaded ✓")

            _, model = self._text_model
            _os.environ["HF_HUB_OFFLINE"] = _prev_offline  # restore
            vec = model.encode(
                str(text)[:3000],
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            return vec.astype(np.float32)

        except Exception as e:
            logger.warning("SBERT failed (" + str(e) + ")")
            return None

    # ── Image: CLIP ViT-L/14 ──────────────────────────────────────────

    def _encode_image(self, image_source: Any) -> np.ndarray:
        if _USE_STUB:
            return self._stub(str(image_source), 1)
        try:
            from transformers import CLIPProcessor, CLIPModel
            from PIL import Image
            import io, torch

            if self._vision_model is None:
                name = self.config.embedding.vision_model   # ViT-L/14
                logger.info(f"Loading CLIP {name} on {self.device}...")
                proc = CLIPProcessor.from_pretrained(name)
                mdl  = CLIPModel.from_pretrained(name, torch_dtype=torch.float32)
                mdl  = mdl.to(self.device)
                mdl.eval()
                # Auto-detect CLIP output dim — base/32=512, large/14=768
                clip_out_dim = mdl.config.projection_dim
                if clip_out_dim != self.dim:
                    proj = torch.nn.Linear(clip_out_dim, self.dim, bias=False)
                    torch.nn.init.xavier_uniform_(proj.weight)
                    proj = proj.to(self.device)
                    proj.eval()
                else:
                    proj = None
                self._vision_model = (proc, mdl, proj)
                logger.info("CLIP " + name + " loaded (out_dim=" + str(clip_out_dim) + ")")

            proc, mdl, proj = self._vision_model

            if isinstance(image_source, (bytes, bytearray)):
                img = Image.open(io.BytesIO(bytes(image_source))).convert("RGB")
            else:
                img = Image.open(str(image_source)).convert("RGB")

            inputs = proc(images=img, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                feat = mdl.get_image_features(**inputs)
                if proj is not None:
                    vec = proj(feat.to(torch.float32)).squeeze(0)
                else:
                    vec = feat.squeeze(0)

            return vec.cpu().numpy().astype(np.float32)

        except ImportError:
            logger.warning("CLIP needs: pip install transformers torch Pillow")
            return self._stub(str(image_source), 1)
        except Exception as e:
            logger.warning(f"Image encoding failed ({e})")
            return self._stub(str(image_source), 1)

    # ── Audio: Whisper-large-v3 → bge-m3 ─────────────────────────────

    def _encode_audio(self, audio_source: Any) -> np.ndarray:
        if _USE_STUB:
            return self._stub(str(audio_source), 2)
        try:
            import whisper, tempfile, os as _os

            if self._audio_model is None:
                model_name = "large-v3" if self.device == "cuda" else "base"
                logger.info(f"Loading Whisper {model_name} on {self.device}...")
                self._audio_model = whisper.load_model(model_name, device=self.device)
                logger.info(f"Whisper {model_name} loaded ✓")

            if isinstance(audio_source, (bytes, bytearray)):
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                    f.write(bytes(audio_source)); tmp = f.name
                try:
                    transcript = self._audio_model.transcribe(tmp).get("text", "")
                finally:
                    _os.unlink(tmp)
            elif _os.path.exists(str(audio_source)):
                transcript = self._audio_model.transcribe(str(audio_source)).get("text", "")
            else:
                return self._stub(str(audio_source), 2)

            if not transcript.strip():
                return self._stub(str(audio_source), 2)

            logger.debug(f"Whisper transcript: {transcript[:100]}")
            return self._encode_text(transcript)

        except Exception as e:
            logger.warning(f"Audio encoding failed ({e})")
            return self._stub(str(audio_source), 2)

    # ── Helpers ───────────────────────────────────────────────────────

    def _stub(self, text: str, seed_offset: int) -> np.ndarray:
        seed = (abs(hash(str(text))) + seed_offset) % (2 ** 32)
        return np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32)

    @staticmethod
    def _normalise(vec: np.ndarray) -> np.ndarray:
        v = vec.astype(np.float32)
        n = np.linalg.norm(v)
        return (v / n) if n > 1e-9 else v
