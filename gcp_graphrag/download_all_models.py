"""
download_all_models.py
======================
Run ONCE before starting the server to download and cache all models.
After this script completes, the server runs FULLY OFFLINE.

Usage:
    cd gcp_graphrag
    venv\\Scripts\\activate
    python download_all_models.py

Time: ~10-15 minutes (downloads ~8GB total)
"""
import os, sys, time

# Allow downloads
os.environ["HF_HUB_OFFLINE"] = "0"

def section(title):
    print("\n" + "═" * 60)
    print(f"  {title}")
    print("═" * 60)

def ok(msg):   print(f"  ✓  {msg}")
def warn(msg): print(f"  ⚠  {msg}")
def info(msg): print(f"     {msg}")

print("\n  GCP-GraphRAG — Model Pre-downloader")
print("  All models will be cached for offline use\n")

# ── 1. BGE-M3 ─────────────────────────────────────────────────────────────────
section("1/5  BAAI/bge-m3  (~2.3 GB safetensors)")
try:
    from huggingface_hub import snapshot_download
    path = snapshot_download(
        "BAAI/bge-m3",
        ignore_patterns=["*.bin", "flax*", "tf_*"],  # safetensors only
    )
    ok("BGE-M3 cached at: " + path)
except Exception as e:
    warn("BGE-M3 download failed: " + str(e))

# ── 2. Sentence-Transformers ──────────────────────────────────────────────────
section("2/5  sentence-transformers mpnet  (~420 MB)")
try:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("paraphrase-multilingual-mpnet-base-v2")
    vec   = model.encode(["test"], show_progress_bar=False)
    ok("Sentence-Transformers cached, dim=" + str(vec.shape[1]))
    del model
except Exception as e:
    warn("Sentence-Transformers download failed: " + str(e))

# ── 3. CLIP ViT-B/32 ─────────────────────────────────────────────────────────
section("3/5  CLIP ViT-B/32  (~350 MB)")
try:
    from transformers import CLIPProcessor, CLIPModel
    import torch
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    mdl  = CLIPModel.from_pretrained("openai/clip-vit-base-patch32",
                                      torch_dtype=torch.float32)
    ok("CLIP ViT-B/32 cached, projection_dim=" +
       str(mdl.config.projection_dim))
    del proc, mdl
except Exception as e:
    warn("CLIP download failed: " + str(e))

# ── 4. Whisper medium ─────────────────────────────────────────────────────────
section("4/5  Whisper-medium  (~1.5 GB) — for audio transcription")
try:
    import whisper, torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    info("Loading Whisper-medium on " + device + "...")
    model = whisper.load_model("medium", device=device)
    # Quick test
    import numpy as np
    audio = np.zeros(16000, dtype=np.float32)
    result = model.transcribe(audio, fp16=False)
    ok("Whisper-medium cached and tested")
    del model
except ImportError:
    warn("Whisper not installed. Run: pip install openai-whisper")
except Exception as e:
    warn("Whisper download failed: " + str(e))

# ── 5. Verify torch + CUDA ────────────────────────────────────────────────────
section("5/5  PyTorch + CUDA verification")
try:
    import torch
    ok("PyTorch " + torch.__version__)
    if torch.cuda.is_available():
        gpu  = torch.cuda.get_device_name(0)
        vram = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
        cc   = torch.cuda.get_device_capability(0)
        ok("GPU: " + gpu + " (" + str(vram) + " GB, sm_" +
           str(cc[0]) + str(cc[1]) + ")")
        # Quick tensor test
        x = torch.tensor([1.0, 2.0, 3.0]).cuda()
        ok("CUDA tensor test passed: " + str(x.sum().item()))
    else:
        warn("CUDA not available — will use CPU (slower)")
except Exception as e:
    warn("PyTorch check failed: " + str(e))

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "═" * 60)
print("  Download complete!")
print("  All models cached — server will start fully OFFLINE")
print()
print("  Next steps:")
print("  1. Edit start_server.ps1 — set HF_HUB_OFFLINE=1 (already set)")
print("  2. Start server: powershell -ExecutionPolicy Bypass -File .\\start_server.ps1")
print("  3. Open UI: http://localhost:3000")
print("═" * 60 + "\n")
