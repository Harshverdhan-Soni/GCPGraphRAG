# fix_embedder.ps1
# Run from inside gcp_graphrag/ directory:
# powershell -ExecutionPolicy Bypass -File fix_embedder.ps1

$target = "retrieval\embedder.py"
Write-Host "Writing clean embedder.py to $target ..." -ForegroundColor Cyan

$content = @'
"""
Multimodal Embedder - GCP-GraphRAG
====================================
Text  : BAAI/bge-m3 via transformers (safetensors, GPU, 1024-dim)
Image : CLIP ViT-B/32 (GPU, projected to 1024-dim)
Audio : Whisper -> BGE-M3

NO sentence_transformers. NO fallback to 768-dim. Always 1024-dim.
"""
import os
import logging
import numpy as np
from typing import Any
from config.settings import PipelineConfig

logger = logging.getLogger(__name__)

_USE_STUB = os.getenv("USE_STUB_EMBEDDINGS", "0") == "1"
BGE_DIM   = 1024
CLIP_DIM  = 512


def _detect_device(prefer_gpu=True):
    if not prefer_gpu:
        return "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
            logger.info("GPU detected: " + name + " (" + str(vram) + " GB VRAM)")
            return "cuda"
    except ImportError:
        pass
    logger.info("No GPU - using CPU")
    return "cpu"


class MultimodalEmbedder:
    def __init__(self, config: PipelineConfig):
        self.config     = config
        self.dim        = BGE_DIM
        self.device     = _detect_device(config.embedding.use_gpu)
        self._bge_tok   = None
        self._bge_mdl   = None
        self._clip_proc = None
        self._clip_mdl  = None
        self._clip_proj = None
        self._whisper   = None
        logger.info("Embedder initialized on device: " + self.device)

    # Public API
    def encode_query(self, query, lang="en"):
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
        if m == "image": return self._image(c)
        if m == "audio": return self._audio(c)
        return self._text(str(c))

    # BGE-M3 - only text encoder
    def _load_bge(self):
        if self._bge_tok is not None:
            return
        import torch
        from transformers import AutoTokenizer, AutoModel
        logger.info("Loading BGE-M3 from local cache...")
        self._bge_tok = AutoTokenizer.from_pretrained(
            "BAAI/bge-m3", local_files_only=True)
        self._bge_mdl = AutoModel.from_pretrained(
            "BAAI/bge-m3", dtype=torch.float32, local_files_only=True)
        self._bge_mdl = self._bge_mdl.to(self.device)
        self._bge_mdl.eval()
        logger.info("BGE-M3 loaded on " + self.device + " (dim=1024) OK")

    def _text(self, text):
        if _USE_STUB:
            return self._stub(text, 0)
        try:
            import torch
            self._load_bge()
            inputs = self._bge_tok(
                str(text)[:6000],
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                out = self._bge_mdl(**inputs)
            vec = out.last_hidden_state.mean(dim=1).squeeze(0)
            return vec.cpu().to(torch.float32).numpy().astype(np.float32)
        except Exception as e:
            logger.error("BGE-M3 FAILED: " + str(e))
            return self._stub(text, 0)

    # Aliases used by ingest.py
    def _encode_text(self, text):  return self._text(text)
    def _normalise(self, vec):     return self._norm(vec)

    # CLIP image encoder
    def _image(self, source):
        if _USE_STUB:
            return self._stub(str(source), 1)
        try:
            import torch
            from transformers import CLIPProcessor, CLIPModel
            from PIL import Image
            import io

            if self._clip_proc is None:
                name = self.config.embedding.vision_model
                logger.info("Loading CLIP " + name + "...")
                self._clip_proc = CLIPProcessor.from_pretrained(
                    name, local_files_only=True)
                self._clip_mdl  = CLIPModel.from_pretrained(
                    name, torch_dtype=torch.float32,
                    local_files_only=True).to(self.device)
                self._clip_mdl.eval()
                clip_out = self._clip_mdl.config.projection_dim
                if clip_out != self.dim:
                    self._clip_proj = torch.nn.Linear(
                        clip_out, self.dim, bias=False).to(self.device)
                    torch.nn.init.xavier_uniform_(self._clip_proj.weight)
                    self._clip_proj.eval()
                logger.info("CLIP loaded (out=" + str(clip_out) + ") OK")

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
            logger.warning("CLIP failed: " + str(e))
            return self._stub(str(source), 1)

    def _encode_image(self, source): return self._image(source)

    # Whisper audio encoder
    def _audio(self, source):
        if _USE_STUB:
            return self._stub(str(source), 2)
        try:
            import whisper, tempfile, os as _os
            if self._whisper is None:
                size = "medium" if self.device == "cuda" else "base"
                logger.info("Loading Whisper-" + size + "...")
                self._whisper = whisper.load_model(size, device=self.device)
                logger.info("Whisper-" + size + " loaded OK")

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

    def _encode_audio(self, source): return self._audio(source)

    # Utilities
    def _norm(self, vec):
        v = vec.astype(np.float32)
        n = np.linalg.norm(v)
        return v / n if n > 1e-9 else v

    def _stub(self, key, offset):
        seed = (abs(hash(str(key))) + offset) % (2 ** 32)
        return np.random.default_rng(seed).standard_normal(
            self.dim).astype(np.float32)
'@

# Write file
$content | Out-File -FilePath $target -Encoding utf8 -Force

# Verify
$lines = (Get-Content $target).Count
$hasSbert = Select-String -Path $target -Pattern "sentence_transformers" -Quiet
$hasBGE   = Select-String -Path $target -Pattern "_load_bge" -Quiet

Write-Host ""
if ($hasSbert) {
    Write-Host "ERROR: sentence_transformers still present!" -ForegroundColor Red
} else {
    Write-Host "OK: No sentence_transformers found" -ForegroundColor Green
}

if ($hasBGE) {
    Write-Host "OK: BGE-M3 loader present" -ForegroundColor Green
} else {
    Write-Host "ERROR: _load_bge not found!" -ForegroundColor Red
}

Write-Host "Lines written: $lines" -ForegroundColor Cyan
Write-Host ""
Write-Host "Now restart the server:" -ForegroundColor Yellow
Write-Host "  powershell -ExecutionPolicy Bypass -File .\start_server.ps1" -ForegroundColor White
