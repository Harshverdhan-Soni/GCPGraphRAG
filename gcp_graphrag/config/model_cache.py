"""
config/model_cache.py — project-local fallback cache for HF model weights,
for servers with no outbound internet access to huggingface.co.

Why this exists: this platform is being run on at least one machine that
cannot reach huggingface.co at all (confirmed for both mBART and IndicBERT,
same "couldn't connect... couldn't find in cached files" error). bge-m3 and
sentence-transformers/mpnet already work there because they happened to be
downloaded once before, into the OS-level default HF cache (~/.cache/
huggingface or wherever HF_HOME points) — muril, mdeberta, indic-bert, clip,
and mbart never were, and can't be fetched now.

This module is deliberately a SEPARATE, project-local directory —
NOT a replacement for the default HF cache. Anything already working via
the default cache must keep working exactly as before; this is only ever
consulted as a second-chance fallback after that default lookup fails, so
it can never break an already-functioning setup.

Populate it by running, on ANY machine that DOES have internet (from inside
the gcp_graphrag/ directory):
    python scripts/download_models.py --model indic-bert muril mdeberta clip mbart
    (or --all)
then copying the resulting model_cache/ folder onto the offline server, at
the same relative path inside the project directory (gcp_graphrag/model_cache/).
"""
from pathlib import Path

MODEL_CACHE_DIR = Path(__file__).resolve().parent.parent / "model_cache"


def load_hf(model_cls, name: str, **kwargs):
    """
    Load `name` via `model_cls.from_pretrained`, trying (in order):
      1. The ambient default cache / network — i.e. exactly what already
         worked before this module existed. Nothing changes for models that
         are already cached there or reachable over the network.
      2. The project-local MODEL_CACHE_DIR fallback (see module docstring).
      3. A clear, actionable RuntimeError instead of the raw HF connection
         error — telling the caller exactly what command to run and where
         to copy the result.
    """
    try:
        return model_cls.from_pretrained(name, **kwargs)
    except Exception as e_default:
        try:
            return model_cls.from_pretrained(name, cache_dir=str(MODEL_CACHE_DIR), **kwargs)
        except Exception:
            raise RuntimeError(
                f"Could not load '{name}': no internet access to huggingface.co, and it "
                f"isn't in the default cache or in {MODEL_CACHE_DIR}. "
                f"On a machine WITH internet, run (from inside gcp_graphrag/): "
                f"python scripts/download_models.py --all "
                f"— then copy the resulting '{MODEL_CACHE_DIR.name}/' folder "
                f"onto this machine, at the same path inside the project directory. "
                f"Original error: {e_default}"
            ) from e_default
