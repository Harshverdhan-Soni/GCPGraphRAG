"""
Ingest pipeline: read a file → chunk/transcribe → embed → store.

KEY FIX: Images and audio store their FILEPATH as content (not raw bytes).
This enables:
1. Readable display in the UI
2. OCR text extraction from images for text-based retrieval
3. CLIP embedding using the file path directly
4. Proper re-embedding on rebuild

Supported formats
-----------------
Text  : .txt .md .pdf .docx .html .csv .json
Image : .jpg .jpeg .png .webp .gif .bmp
Audio : .mp3 .wav .m4a .ogg .flac .aac
"""
import logging
from pathlib import Path
import numpy as np

from corpus.store import add_document, add_documents_bulk, build_faiss, load_all
from retrieval.embedder import MultimodalEmbedder
from config.settings import PipelineConfig

logger = logging.getLogger(__name__)

SUPPORTED: dict[str, list[str]] = {
    "text":  [".txt", ".md", ".pdf", ".docx", ".html", ".csv", ".json"],
    "image": [".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"],
    "audio": [".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac"],
}
ALL_EXTS = {ext for exts in SUPPORTED.values() for ext in exts}


def ingest_file(
    filepath: str,
    embedder: MultimodalEmbedder,
    source: str = "",
    lang: str = "en",
    provenance_score: float = 0.85,
    chunk_size: int = 400,
    chunk_overlap: int = 50,
    rebuild_index: bool = True,
) -> int:
    path     = Path(filepath)
    ext      = path.suffix.lower()
    modality = _modality(ext)

    if modality is None:
        logger.warning(f"Unsupported extension '{ext}' – skipping {path.name}")
        return 0

    src = source or path.stem

    if modality == "text":
        text   = _read_text(path)
        chunks = _chunk(text, chunk_size, chunk_overlap)
        docs   = [
            {"content": c, "filepath": str(path), "modality": "text",
             "source": src, "lang": lang, "provenance_score": provenance_score}
            for c in chunks
        ]

    elif modality == "image":
        # ── KEY FIX: store filepath as content, NOT raw bytes ──────────
        # Also run OCR to extract text for text-based retrieval fallback
        ocr_text = _ocr_image(path)
        # Store filepath so UI shows it cleanly and embedder can re-read
        content = str(path.resolve())
        if ocr_text:
            # Also add a text chunk from OCR so text queries can find it
            docs = [
                # Primary: image embedding via CLIP
                {"content": content,  "filepath": str(path), "modality": "image",
                 "source": src, "lang": lang, "provenance_score": provenance_score},
                # Secondary: OCR text chunk for text-query retrieval
                {"content": f"[IMAGE: {path.name}] {ocr_text}", "filepath": str(path),
                 "modality": "text", "source": src + "_ocr",
                 "lang": lang, "provenance_score": provenance_score * 0.9},
            ]
        else:
            docs = [
                {"content": content, "filepath": str(path), "modality": "image",
                 "source": src, "lang": lang, "provenance_score": provenance_score}
            ]

    else:  # audio
        # Store filepath as content, not raw bytes
        content = str(path.resolve())
        docs = [{"content": content, "filepath": str(path), "modality": "audio",
                 "source": src, "lang": lang, "provenance_score": provenance_score}]

    for doc in docs:
        emb = _embed(embedder, doc)
        add_document(doc, emb)

    if rebuild_index:
        _, embs = load_all()
        if len(embs) > 0:
            build_faiss(embs)

    logger.info(f"Ingested {path.name}: {len(docs)} chunk(s)")
    return len(docs)


def ingest_folder(
    folder: str,
    embedder: MultimodalEmbedder,
    lang: str = "en",
    provenance_score: float = 0.85,
    chunk_size: int = 400,
    chunk_overlap: int = 50,
) -> dict:
    root    = Path(folder)
    results = {"text": 0, "image": 0, "audio": 0, "skipped": 0, "errors": 0}
    files   = [p for p in root.rglob("*") if p.is_file()]
    logger.info(f"Found {len(files)} files in {folder}")

    for path in files:
        ext = path.suffix.lower()
        if ext not in ALL_EXTS:
            results["skipped"] += 1
            continue
        modality = _modality(ext)
        try:
            n = ingest_file(
                str(path), embedder,
                lang=lang, provenance_score=provenance_score,
                chunk_size=chunk_size, chunk_overlap=chunk_overlap,
                rebuild_index=False,
            )
            results[modality] += n
        except Exception as e:
            logger.error(f"Failed {path.name}: {e}")
            results["errors"] += 1

    _, embs = load_all()
    if len(embs) > 0:
        build_faiss(embs)
    return results


def ingest_files_bulk(
    filepaths: list,
    embedder: MultimodalEmbedder,
    lang: str = "en",
    provenance_score: float = 0.85,
    chunk_size: int = 400,
    chunk_overlap: int = 50,
    batch_flush: int = 500,
    progress_cb=None,
) -> dict:
    """
    Ingest many files (given as an explicit list of paths) using batched
    corpus writes instead of one add_document() call per chunk.

    Use this instead of enqueueing files onto the shared multi-threaded
    ingest worker queue (corpus/worker.py) when importing a large batch at
    once — e.g. hundreds/thousands of converted research-dataset context
    files. add_document()'s per-document read-whole-file/append/write-whole-
    file pattern is O(N) per call (O(N^2) total for N documents) AND, when
    several worker threads call it concurrently, races on embeddings.npy and
    can corrupt it ("file seems not fully written"). This function reads,
    chunks, OCRs and embeds each file the same way ingest_file() does, but
    buffers the resulting (doc, embedding) pairs and flushes them via
    add_documents_bulk() every `batch_flush` documents — one file rewrite per
    batch instead of one per document, and no cross-thread races since it
    runs to completion in a single call/thread.
    """
    results = {"text": 0, "image": 0, "audio": 0, "skipped": 0, "errors": 0,
               "chunks_added": 0, "duplicates": 0}
    buf_docs: list = []
    buf_embs: list = []

    def _flush():
        nonlocal buf_docs, buf_embs
        if not buf_docs:
            return
        summary = add_documents_bulk(buf_docs, buf_embs)
        results["chunks_added"] += summary["added"]
        results["duplicates"]   += summary["duplicates"]
        buf_docs, buf_embs = [], []

    total = len(filepaths)
    for i, filepath in enumerate(filepaths):
        path = Path(filepath)
        ext  = path.suffix.lower()
        modality = _modality(ext)
        if modality is None:
            results["skipped"] += 1
            if progress_cb:
                progress_cb(i + 1, total, f"skipped {path.name} (unsupported type)")
            continue

        try:
            src = path.stem
            if modality == "text":
                text   = _read_text(path)
                chunks = _chunk(text, chunk_size, chunk_overlap)
                docs = [
                    {"content": c, "filepath": str(path), "modality": "text",
                     "source": src, "lang": lang, "provenance_score": provenance_score}
                    for c in chunks
                ]
            elif modality == "image":
                ocr_text = _ocr_image(path)
                content = str(path.resolve())
                if ocr_text:
                    docs = [
                        {"content": content, "filepath": str(path), "modality": "image",
                         "source": src, "lang": lang, "provenance_score": provenance_score},
                        {"content": f"[IMAGE: {path.name}] {ocr_text}", "filepath": str(path),
                         "modality": "text", "source": src + "_ocr",
                         "lang": lang, "provenance_score": provenance_score * 0.9},
                    ]
                else:
                    docs = [{"content": content, "filepath": str(path), "modality": "image",
                             "source": src, "lang": lang, "provenance_score": provenance_score}]
            else:  # audio
                content = str(path.resolve())
                docs = [{"content": content, "filepath": str(path), "modality": "audio",
                         "source": src, "lang": lang, "provenance_score": provenance_score}]

            for doc in docs:
                emb = _embed(embedder, doc)
                buf_docs.append(doc)
                buf_embs.append(emb)

            results[modality] += len(docs)
        except Exception as e:
            logger.error(f"Bulk ingest failed for {path.name}: {e}")
            results["errors"] += 1

        if len(buf_docs) >= batch_flush:
            _flush()
        if progress_cb:
            progress_cb(i + 1, total, f"ingesting {path.name} ({i+1}/{total})")

    _flush()

    _, embs = load_all()
    if len(embs) > 0:
        build_faiss(embs)

    logger.info(f"Bulk ingest complete: {results}")
    return results


# ── Helpers ───────────────────────────────────────────────────────────────

def _modality(ext: str) -> str | None:
    for m, exts in SUPPORTED.items():
        if ext in exts:
            return m
    return None


def _embed(embedder: MultimodalEmbedder, doc: dict) -> np.ndarray:
    m = doc["modality"]
    if m == "text":
        return embedder._normalise(embedder._encode_text(doc["content"]))
    elif m == "image":
        # content is now a filepath string
        return embedder._normalise(embedder._encode_image(doc["content"]))
    else:
        # content is now a filepath string
        return embedder._normalise(embedder._encode_audio(doc["content"]))


def _ocr_image(path: Path) -> str:
    """
    Extract text from image via OCR.
    Tries pytesseract (best), then easyocr, then returns empty string.
    Install: pip install pytesseract easyocr pillow
    Also install Tesseract OCR engine: https://github.com/UB-Mannheim/tesseract/wiki
    """
    try:
        from PIL import Image
        import pytesseract
        img  = Image.open(path)
        text = pytesseract.image_to_string(img).strip()
        if text:
            logger.info(f"OCR extracted {len(text)} chars from {path.name}")
            return text
    except ImportError:
        pass
    except Exception as e:
        logger.debug(f"pytesseract failed on {path.name}: {e}")

    try:
        import easyocr
        reader = easyocr.Reader(["en"])
        results = reader.readtext(str(path), detail=0)
        text    = " ".join(results).strip()
        if text:
            logger.info(f"EasyOCR extracted {len(text)} chars from {path.name}")
            return text
    except ImportError:
        pass
    except Exception as e:
        logger.debug(f"easyocr failed on {path.name}: {e}")

    logger.warning(f"No OCR available for {path.name} — install pytesseract or easyocr")
    return ""


def _read_text(path: Path) -> str:
    ext = path.suffix.lower()
    try:
        if ext == ".pdf":
            from pypdf import PdfReader
            return "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
        if ext == ".docx":
            import docx
            return "\n".join(p.text for p in docx.Document(str(path)).paragraphs)
        if ext == ".html":
            from bs4 import BeautifulSoup
            return BeautifulSoup(path.read_bytes(), "html.parser").get_text(separator="\n")
        if ext == ".csv":
            import csv, io
            rows = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8", errors="replace"))))
            return "\n".join(",".join(r) for r in rows)
        if ext == ".json":
            import json
            data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            return json.dumps(data, indent=2) if isinstance(data, (dict, list)) else str(data)
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        logger.warning(f"Could not read {path.name}: {e} – treating as empty")
        return ""


def _chunk(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks, i = [], 0
    while i < len(words):
        chunks.append(" ".join(words[i: i + size]))
        i += size - overlap
    return chunks
