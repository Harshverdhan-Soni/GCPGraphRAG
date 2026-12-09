"""
scripts/download_models.py — run this on a machine WITH internet access to
pre-fetch model weights into a portable, project-local cache folder
(config/model_cache.py's MODEL_CACHE_DIR), then copy that folder onto an
offline server so retrieval/embedder.py and generation/generator.py can load
the same models without ever touching the network.

Why this exists: bge-m3 and sentence-transformers/mpnet already work on a
fully offline server because they happened to be downloaded once before,
into the OS-level default HF cache. muril, mdeberta, indic-bert, clip, and
mbart never were — and an offline server can never fetch them itself. This
script is the supported way to provision them: do the download somewhere
with a working connection (a laptop, a phone hotspot, anywhere), then move
the resulting folder over (USB drive, internal file share, git, whatever's
available — it's just a directory of files, nothing environment-specific).

Usage (run from inside the gcp_graphrag/ directory):
    python scripts/download_models.py --all
    python scripts/download_models.py --model indic-bert muril mdeberta
    python scripts/download_models.py --model mbart

Model ids match config/model_registry.py's EMBEDDING_MODELS / GENERATION_MODELS
keys (not raw HF repo ids), so this stays in sync with the registry
automatically — add a model there and it becomes downloadable here too.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import model_registry
from config.model_cache import MODEL_CACHE_DIR


def _hf_repo_ids() -> dict:
    """{registry_id: hf_repo_id} for every model actually hosted on the HF
    Hub (skips 'stub' and anything served via Ollama instead)."""
    ids = {}
    for mid, info in model_registry.EMBEDDING_MODELS.items():
        if info.get("hf_name"):
            ids[mid] = info["hf_name"]
    for mid, info in model_registry.GENERATION_MODELS.items():
        if info.get("hf_name"):
            ids[mid] = info["hf_name"]
    return ids


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model", nargs="+", default=None,
        help="Model id(s) from config/model_registry.py, e.g. indic-bert muril mbart",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Download every HF-hosted model in the registry (several GB — mbart alone is ~2.4GB)",
    )
    args = parser.parse_args()

    all_ids = _hf_repo_ids()

    if args.all:
        targets = list(all_ids.keys())
    elif args.model:
        unknown = [m for m in args.model if m not in all_ids]
        if unknown:
            print(f"Unknown model id(s): {unknown}")
            print(f"Choose from: {sorted(all_ids.keys())}")
            sys.exit(1)
        targets = args.model
    else:
        parser.print_help()
        sys.exit(1)

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Install huggingface_hub first:  pip install huggingface_hub")
        sys.exit(1)

    MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading into: {MODEL_CACHE_DIR}\n")

    ok, failed = [], []
    for mid in targets:
        repo_id = all_ids[mid]
        print(f"[{mid}] {repo_id} ...")
        try:
            snapshot_download(repo_id=repo_id, cache_dir=str(MODEL_CACHE_DIR))
            print(f"[{mid}] done ✓")
            ok.append(mid)
        except Exception as e:
            print(f"[{mid}] FAILED: {e}")
            failed.append(mid)

    print(f"\n{len(ok)} succeeded, {len(failed)} failed.")
    if ok:
        print(
            f"\nCopy this folder onto the offline server, at the same relative path "
            f"inside the project directory:\n  {MODEL_CACHE_DIR}"
        )
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
