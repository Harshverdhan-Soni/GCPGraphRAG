"""
research/datasets.py — dataset acquisition & conversion.

Implements the folder layout and conversion logic specified in
GCP-GraphRAG_Benchmark_Data_Guide.md:

    GCPGraphRAG/                        (repo root)
    |-- gcp_graphrag/
    |   `-- corpus/files/research_eval/<dataset>/   <- contexts pushed here for ingestion
    `-- eval/
        |-- hotpotqa/{contexts/, queries.jsonl}
        |-- musique/{contexts/, queries.jsonl}
        |-- indicqa_<lang>/{contexts/, queries.jsonl}
        |-- docvqa/{contexts/, queries.jsonl}
        `-- own_corpus/queries.jsonl              (contexts already live in corpus/files/)

`queries.jsonl` rows: {"id":..., "question":..., "gold_answer":..., "gold_sources":[...], "lang":...}

Every prepare_* function is idempotent (safe to re-run) and never touches
corpus/files/ directly — call push_contexts() explicitly to do that, so a
dataset can be converted and inspected before it is ingested.
"""
import json
import os
import logging
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────
# research/datasets.py lives at gcp_graphrag/research/ -> repo root is 2 up.
_THIS_DIR   = Path(__file__).resolve().parent
GCP_ROOT    = _THIS_DIR.parent                      # .../GCPGraphRAG/gcp_graphrag
REPO_ROOT   = GCP_ROOT.parent                        # .../GCPGraphRAG
EVAL_ROOT   = REPO_ROOT / "eval"
CORPUS_RESEARCH_DIR = GCP_ROOT / "corpus" / "files" / "research_eval"

KNOWN_DATASETS = ["hotpotqa", "musique", "indicqa", "docvqa", "own_corpus"]

# Direct-download mirror of the official HotpotQA dev-distractor split (pinned
# to a specific commit for reproducibility). Overridable via env var in case
# the mirror moves or you want to pin a different revision.
HOTPOTQA_DEV_DISTRACTOR_URL = os.getenv(
    "HOTPOTQA_DEV_DISTRACTOR_URL",
    "https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/"
    "7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json",
)


def _raw_cache_dir(dataset: str, lang: str = None) -> Path:
    d = eval_dir(dataset, lang) / "_raw"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _download_file(url: str, dest: Path, progress_cb=None) -> Path:
    """Streams `url` to `dest`. Idempotent — skips re-downloading if `dest`
    already exists and is non-empty. Downloads to a .part file first so a
    crash mid-download can't leave a corrupt cached file behind."""
    if dest.exists() and dest.stat().st_size > 0:
        logger.info(f"Using cached download: {dest}")
        return dest

    import requests
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    logger.info(f"Downloading {url} -> {dest}")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        downloaded = 0
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                if progress_cb and total:
                    progress_cb(downloaded, total,
                                f"downloading {dest.name}: {downloaded // 1024}KB/{total // 1024}KB")
    tmp.rename(dest)
    return dest


def _hf_parquet_entries(dataset_id: str, config: str = None) -> list:
    """
    Queries the Hugging Face `datasets-server` parquet API, which exposes an
    auto-converted Parquet copy of virtually every public dataset on the Hub
    (used to power the dataset viewer) — independent of whatever loading
    mechanism the dataset repo itself ships.

    This matters because `datasets` >= 4.0 dropped support for community
    "loading script" datasets / `trust_remote_code` entirely, which breaks
    `load_dataset(repo_id, config, ...)` for older script-based repos such as
    `hotpot_qa` and `ai4bharat/IndicQA`. Going through the parquet API and the
    generic built-in "parquet" builder sidesteps that breakage completely.
    """
    import requests
    params = {"dataset": dataset_id}
    if config:
        params["config"] = config
    r = requests.get("https://datasets-server.huggingface.co/parquet", params=params, timeout=30)
    r.raise_for_status()
    entries = r.json().get("parquet_files", [])
    if not entries:
        raise RuntimeError(
            f"HF datasets-server has no Parquet files for dataset='{dataset_id}' config='{config}'. "
            f"Check https://huggingface.co/datasets/{dataset_id} for the current config/split names."
        )
    return entries


def _hf_parquet_urls(dataset_id: str, config: str = None, split: str = None) -> list:
    entries = _hf_parquet_entries(dataset_id, config=config)
    if split:
        entries = [e for e in entries if e.get("split") == split]
    if not entries:
        available = sorted({e.get("split") for e in _hf_parquet_entries(dataset_id, config=config)})
        raise RuntimeError(
            f"No Parquet files for dataset='{dataset_id}' config='{config}' split='{split}'. "
            f"Available splits: {available}"
        )
    return [e["url"] for e in entries]


def _load_hf_dataset_via_parquet(dataset_id: str, config: str = None, split: str = None) -> list:
    """Loads a HF dataset by discovering its auto-converted Parquet files and
    reading them with the generic (always-supported) 'parquet' builder — see
    `_hf_parquet_entries` docstring for why this is preferred over
    `load_dataset(dataset_id, config)` for legacy script-based datasets."""
    from datasets import load_dataset
    urls = _hf_parquet_urls(dataset_id, config=config, split=split)
    ds = load_dataset("parquet", data_files=urls, split="train")
    return list(ds)


def _dataset_dir_name(dataset: str, lang: str = None) -> str:
    if dataset == "indicqa":
        return f"indicqa_{lang or 'hi'}"
    return dataset


def eval_dir(dataset: str, lang: str = None) -> Path:
    return EVAL_ROOT / _dataset_dir_name(dataset, lang)


def contexts_dir(dataset: str, lang: str = None) -> Path:
    return eval_dir(dataset, lang) / "contexts"


def queries_path(dataset: str, lang: str = None) -> Path:
    return eval_dir(dataset, lang) / "queries.jsonl"


def corpus_target_dir(dataset: str, lang: str = None) -> Path:
    return CORPUS_RESEARCH_DIR / _dataset_dir_name(dataset, lang)


# ── Status / listing ───────────────────────────────────────────────────────

def dataset_status(dataset: str, lang: str = None) -> dict:
    name = _dataset_dir_name(dataset, lang)
    qp   = queries_path(dataset, lang)
    cd   = contexts_dir(dataset, lang)
    n_queries  = 0
    if qp.exists():
        with qp.open(encoding="utf-8") as f:
            n_queries = sum(1 for line in f if line.strip())
    n_contexts = len(list(cd.glob("*"))) if cd.exists() else 0
    pushed     = corpus_target_dir(dataset, lang).exists()
    return {
        "name": name, "base_dataset": dataset,
        "prepared": qp.exists() and n_queries > 0,
        "num_queries": n_queries, "num_contexts": n_contexts,
        "pushed_to_corpus": pushed,
        "queries_path": str(qp), "contexts_dir": str(cd),
    }


def list_datasets() -> dict:
    out = {}
    for d in KNOWN_DATASETS:
        if d == "indicqa":
            for lang in ("hi", "bn", "ta", "te", "as"):
                key = _dataset_dir_name(d, lang)
                out[key] = dataset_status(d, lang)
        else:
            out[d] = dataset_status(d)
    return out


def load_queries(dataset: str, lang: str = None, limit: int = None) -> list:
    qp = queries_path(dataset, lang)
    if not qp.exists():
        return []
    rows = []
    with qp.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def _write_queries(dataset: str, lang: str, rows: list):
    qp = queries_path(dataset, lang)
    qp.parent.mkdir(parents=True, exist_ok=True)
    with qp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ── HotpotQA ─────────────────────────────────────────────────────────────

def prepare_hotpotqa(limit: int = None, source_file: str = None,
                      split: str = "validation", progress_cb=None) -> dict:
    """
    Prefer the dev-distractor split (see Data Guide Sec.1) — it ships both the
    supporting-fact paragraphs and distractor paragraphs, letting GCP's
    pruning be evaluated on whether it discards the distractors.

    Three ways to get the data in, tried in this order:
      1. source_file=<path to a local hotpot_dev_distractor_v1.json> — used
         verbatim, fully offline.
      2. Direct download of HOTPOTQA_DEV_DISTRACTOR_URL (a pinned mirror of
         the official dev-distractor file) — cached under
         eval/hotpotqa/_raw/ so it's only fetched once.
      3. Hugging Face `datasets` library (`hotpot_qa`, config `distractor`) —
         fallback if the direct download fails (e.g. mirror moved, no network).
    """
    cdir = contexts_dir("hotpotqa")
    cdir.mkdir(parents=True, exist_ok=True)

    if source_file:
        with open(source_file, encoding="utf-8") as f:
            data = json.load(f)
    else:
        raw_path = _raw_cache_dir("hotpotqa") / "hotpot_dev_distractor_v1.json"
        try:
            _download_file(HOTPOTQA_DEV_DISTRACTOR_URL, raw_path, progress_cb=progress_cb)
            with raw_path.open(encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            logger.warning(
                f"Direct HotpotQA download from {HOTPOTQA_DEV_DISTRACTOR_URL} failed ({e}); "
                f"falling back to the `datasets` library."
            )
            data = _load_hotpotqa_via_hf(split=split)

    if limit:
        data = data[:limit]

    rows = []
    for i, item in enumerate(data):
        for title, sentences in item["context"]:
            fname = cdir / f"{_safe_name(title)}.txt"
            if not fname.exists():
                fname.write_text(" ".join(sentences), encoding="utf-8")
        rows.append({
            "id": item.get("_id", f"hotpot_{i}"),
            "question": item["question"],
            "gold_answer": item["answer"],
            "gold_sources": [title for title, _ in item["supporting_facts"]],
            "lang": "en",
        })
        if progress_cb:
            progress_cb(i + 1, len(data), f"hotpotqa convert {i+1}/{len(data)}")

    _write_queries("hotpotqa", None, rows)
    logger.info(f"HotpotQA prepared: {len(rows)} queries, {len(list(cdir.glob('*.txt')))} context files")
    return dataset_status("hotpotqa")


def _load_hotpotqa_via_hf(split="validation"):
    """Fallback used only if the direct HOTPOTQA_DEV_DISTRACTOR_URL download
    fails. Tries the HF parquet API first (robust to `datasets` >= 4.0), then
    the classic script-based loader as a last resort (works on older
    `datasets` installs that still support trust_remote_code)."""
    try:
        import datasets as _hf_datasets_pkg  # noqa: F401
    except ImportError:
        raise RuntimeError(
            "The `datasets` package is not installed and the direct download failed. "
            "Install it (`pip install datasets`) or download "
            "hotpot_dev_distractor_v1.json from https://hotpotqa.github.io/ and pass "
            "source_file=<path> instead."
        )

    last_err = None
    for repo_id in ("hotpotqa/hotpot_qa", "hotpot_qa"):
        try:
            data = _load_hf_dataset_via_parquet(repo_id, config="distractor", split=split)
            return _normalise_hotpotqa_rows(data)
        except Exception as e:
            last_err = e

    from datasets import load_dataset
    for repo_id in ("hotpotqa/hotpot_qa", "hotpot_qa"):
        try:
            ds = load_dataset(repo_id, "distractor", split=split, trust_remote_code=True)
            return _normalise_hotpotqa_rows(ds)
        except Exception as e:
            last_err = e

    raise RuntimeError(
        f"Could not load HotpotQA via the HF parquet API or the `datasets` library ({last_err}). "
        "Download hotpot_dev_distractor_v1.json manually from "
        "https://hotpotqa.github.io/ and call prepare with source_file=<path>."
    )


def _normalise_hotpotqa_rows(ds) -> list:
    out = []
    for item in ds:
        # HF schema: context = {"title": [...], "sentences": [[...], ...]}
        ctx = item["context"]
        titles = ctx["title"] if isinstance(ctx, dict) else [t for t, _ in ctx]
        sents  = ctx["sentences"] if isinstance(ctx, dict) else [s for _, s in ctx]
        sf = item["supporting_facts"]
        sf_titles = sf["title"] if isinstance(sf, dict) else [t for t, _ in sf]
        out.append({
            "_id": item.get("id", item.get("_id")),
            "question": item["question"],
            "answer": item["answer"],
            "context": list(zip(titles, sents)),
            "supporting_facts": [(t, None) for t in sf_titles],
        })
    return out


# ── MuSiQue ──────────────────────────────────────────────────────────────

def prepare_musique(limit: int = None, source_file: str = None, progress_cb=None) -> dict:
    """
    MuSiQue has no single canonical HF id (hosted on Google Drive/Zenodo, see
    https://github.com/StonyBrookNLP/musique). source_file should point at the
    downloaded musique_ans_v1.0_dev.jsonl (one JSON object per line). Falls
    back to trying a community HF mirror if no source_file is given.
    """
    cdir = contexts_dir("musique")
    cdir.mkdir(parents=True, exist_ok=True)

    if source_file:
        data = []
        with open(source_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
    else:
        data = _load_musique_via_hf()

    if limit:
        data = data[:limit]

    rows = []
    for i, item in enumerate(data):
        paragraphs = item.get("paragraphs", [])
        supporting_titles = []
        for p in paragraphs:
            title = p.get("title", f"para_{i}_{p.get('idx', 0)}")
            text  = p.get("paragraph_text", "")
            fname = cdir / f"{_safe_name(title)}.txt"
            if not fname.exists():
                fname.write_text(text, encoding="utf-8")
            if p.get("is_supporting"):
                supporting_titles.append(title)
        rows.append({
            "id": item.get("id", f"musique_{i}"),
            "question": item.get("question", ""),
            "gold_answer": item.get("answer", ""),
            "gold_sources": supporting_titles,
            "lang": "en",
        })
        if progress_cb:
            progress_cb(i + 1, len(data), f"musique convert {i+1}/{len(data)}")

    _write_queries("musique", None, rows)
    logger.info(f"MuSiQue prepared: {len(rows)} queries")
    return dataset_status("musique")


_MUSIQUE_HF_CANDIDATES = [
    ("dgslibisey/MuSiQue", None),
    ("bdsaglam/musique", "answerable"),
    ("bdsaglam/musique", "default"),
]
_MUSIQUE_SPLIT_CANDIDATES = ["validation", "dev", "test"]


def _load_musique_via_hf():
    """
    Best-effort only: tries a handful of known community HF mirrors, in order.
    These mirrors occasionally reshape or resize the data (or go stale), so
    this is inherently less reliable than the HotpotQA direct-download path.
    If every candidate fails, raises with the FULL list of attempts (not just
    the last one) so the actual problem is diagnosable, and points at the
    always-correct fallback: download musique_ans_v1.0_dev.jsonl from the
    official repo and pass source_file=<path>.
    """
    try:
        import datasets as _hf_datasets_pkg  # noqa: F401
    except ImportError:
        raise RuntimeError(
            "The `datasets` package is not installed and no source_file was given. "
            "Download MuSiQue from https://github.com/StonyBrookNLP/musique and pass "
            "source_file=<path to musique_ans_v1.0_dev.jsonl>."
        )

    attempts = []
    for dataset_id, config in _MUSIQUE_HF_CANDIDATES:
        for split in _MUSIQUE_SPLIT_CANDIDATES:
            try:
                data = _load_hf_dataset_via_parquet(dataset_id, config=config, split=split)
                if data:
                    logger.info(f"MuSiQue loaded from {dataset_id} (config={config}, split={split}, n={len(data)})")
                    return data
                attempts.append((dataset_id, config, split, "loaded but 0 rows"))
            except Exception as e:
                attempts.append((dataset_id, config, split, str(e)))
                continue

    detail = "; ".join(f"{d}[{c}]/{s}: {err}" for d, c, s, err in attempts)
    logger.error(f"All MuSiQue HF mirror attempts failed: {detail}")
    raise RuntimeError(
        f"Could not load MuSiQue from any known HF mirror after {len(attempts)} attempts "
        f"({detail}). These community mirrors are not guaranteed stable — the reliable path "
        "is to download musique_ans_v1.0_dev.jsonl yourself from "
        "https://github.com/StonyBrookNLP/musique (Google Drive/Zenodo link in that repo's "
        "README) and call prepare with source_file=<path to that .jsonl file>."
    )


# ── IndicQA ──────────────────────────────────────────────────────────────

INDICQA_LANGS = ["hi", "bn", "ta", "te", "as"]

# ai4bharat/IndicQA's HF dataset viewer is disabled ("this dataset repo
# requires arbitrary Python code execution"), which means HF's automatic
# Parquet conversion never ran for it — the datasets-server Parquet API has
# nothing to serve here (unlike MuSiQue's community mirrors, which ARE
# genuinely parquet-native). However, IndicQA.py (the repo's own loading
# script) reveals that the raw per-language SQuAD-style JSON files are
# committed straight into the repo under data/, independent of the script —
# so they can be fetched with a plain HTTP GET, exactly like the HotpotQA
# direct-download fix. Confirmed present via the Hub tree API: data/indicqa.
# {as,bn,gu,hi,kn,ml,mr,or,pa,ta,te}.json.
INDICQA_DIRECT_URL_TMPL = (
    "https://huggingface.co/datasets/ai4bharat/IndicQA/resolve/main/data/indicqa.{lang}.json"
)


def _load_indicqa_direct(lang: str, progress_cb=None) -> list:
    """Downloads data/indicqa.<lang>.json directly (see module comment above)
    and flattens its SQuAD-style nesting (data -> paragraphs -> qas) into the
    same flat {"context","question","id","answers"} shape the parquet/legacy
    loading paths already produce, so prepare_indicqa()'s row-building code
    doesn't need to care which path was used."""
    url  = INDICQA_DIRECT_URL_TMPL.format(lang=lang)
    dest = _raw_cache_dir("indicqa", lang) / f"indicqa.{lang}.json"
    _download_file(url, dest, progress_cb=progress_cb)
    with dest.open(encoding="utf-8") as f:
        payload = json.load(f)

    flat = []
    for article in payload.get("data", []):
        for paragraph in article.get("paragraphs", []):
            context = (paragraph.get("context") or "").strip()
            for qa in paragraph.get("qas", []):
                answers = qa.get("answers", []) or []
                flat.append({
                    "context": context,
                    "question": (qa.get("question") or "").strip(),
                    "id": qa.get("id"),
                    "answers": {
                        "text": [(a.get("text") or "").strip() for a in answers],
                        "answer_start": [a.get("answer_start") for a in answers],
                    },
                })
    return flat


def prepare_indicqa(lang: str = "hi", limit: int = None, progress_cb=None) -> dict:
    """
    ai4bharat/IndicQA — per Data Guide Sec.3. Three loading paths, tried in
    this order, with every failure collected so a real diagnosis is possible
    if all three fail:
      1. Direct HTTP download of data/indicqa.<lang>.json straight from the
         repo (see _load_indicqa_direct docstring) — this is the one that
         actually works given the repo's viewer/Parquet-conversion is
         disabled.
      2. HF datasets-server Parquet API — kept in case HF's auto-conversion
         starts working for this repo in the future.
      3. Legacy `datasets.load_dataset(..., trust_remote_code=True)` — only
         works on `datasets` < 4.0 installs.
    """
    if lang not in INDICQA_LANGS:
        raise ValueError(f"lang must be one of {INDICQA_LANGS} (matches the platform's supported Indic languages)")

    cdir = contexts_dir("indicqa", lang)
    cdir.mkdir(parents=True, exist_ok=True)

    errors = []
    data = None
    try:
        data = _load_indicqa_direct(lang, progress_cb=progress_cb)
        if not data:
            data = None
            errors.append("direct download: parsed to 0 rows")
    except Exception as e:
        errors.append(f"direct download ({INDICQA_DIRECT_URL_TMPL.format(lang=lang)}): {e}")

    config = f"indicqa.{lang}"
    if data is None:
        try:
            entries = _hf_parquet_entries("ai4bharat/IndicQA", config=config)
            splits_available = sorted({e.get("split") for e in entries if e.get("split")})
            split = "test" if "test" in splits_available else (splits_available[0] if splits_available else None)
            data = _load_hf_dataset_via_parquet("ai4bharat/IndicQA", config=config, split=split)
        except Exception as e:
            errors.append(f"HF parquet API: {e}")

    if data is None:
        try:
            from datasets import load_dataset
            ds = load_dataset("ai4bharat/IndicQA", config, trust_remote_code=True)
            split = "test" if "test" in ds else list(ds.keys())[0]
            data = list(ds[split])
        except Exception as e2:
            errors.append(f"legacy `datasets` loader: {e2}")

    if data is None:
        raise RuntimeError(
            f"Could not load IndicQA for lang='{lang}' via any path — "
            + "; ".join(errors)
            + ". Check https://huggingface.co/datasets/ai4bharat/IndicQA/tree/main/data "
              "for the current file layout, or pass a manually downloaded file."
        )

    if limit:
        data = data[:limit]

    rows = []
    seen_contexts = {}
    for i, item in enumerate(data):
        ctx = item.get("context", "")
        ctx_key = hash(ctx)
        if ctx_key not in seen_contexts:
            title = f"indicqa_{lang}_ctx_{len(seen_contexts)}"
            (cdir / f"{title}.txt").write_text(ctx, encoding="utf-8")
            seen_contexts[ctx_key] = title
        title = seen_contexts[ctx_key]

        answers = item.get("answers", {})
        texts = answers.get("text", []) if isinstance(answers, dict) else []
        gold_answer = texts[0] if texts else ""

        rows.append({
            "id": item.get("id", f"indicqa_{lang}_{i}"),
            "question": item.get("question", ""),
            "gold_answer": gold_answer,
            "gold_sources": [title],
            "lang": lang,
        })
        if progress_cb:
            progress_cb(i + 1, len(data), f"indicqa.{lang} convert {i+1}/{len(data)}")

    _write_queries("indicqa", lang, rows)
    logger.info(f"IndicQA[{lang}] prepared: {len(rows)} queries, {len(seen_contexts)} unique contexts")
    return dataset_status("indicqa", lang)


# ── DocVQA ───────────────────────────────────────────────────────────────

def prepare_docvqa(image_dir: str, json_path: str, limit: int = None, progress_cb=None) -> dict:
    """
    DocVQA (https://www.docvqa.org/) requires registration for the full set;
    the dev/sample set can be downloaded directly. image_dir should contain
    the scanned document images; json_path the accompanying QA annotations
    (docId/questionId/question/answers, per the official release format).
    Images are copied as-is — GCP-GraphRAG's existing OCR ingestion path
    extracts text from them exactly like a real scanned circular.
    """
    cdir = contexts_dir("docvqa")
    cdir.mkdir(parents=True, exist_ok=True)

    with open(json_path, encoding="utf-8") as f:
        payload = json.load(f)
    data = payload.get("data", payload) if isinstance(payload, dict) else payload
    if limit:
        data = data[:limit]

    img_root = Path(image_dir)
    rows = []
    copied = set()
    for i, item in enumerate(data):
        image_name = item.get("image") or item.get("image_path") or item.get("page_image")
        if not image_name:
            continue
        src = img_root / Path(image_name).name
        if src.exists() and src.name not in copied:
            shutil.copy2(src, cdir / src.name)
            copied.add(src.name)

        answers = item.get("answers", [])
        gold_answer = answers[0] if answers else ""
        rows.append({
            "id": item.get("questionId", f"docvqa_{i}"),
            "question": item.get("question", ""),
            "gold_answer": gold_answer,
            "gold_sources": [Path(image_name).name] if image_name else [],
            "lang": "en",
        })
        if progress_cb:
            progress_cb(i + 1, len(data), f"docvqa convert {i+1}/{len(data)}")

    _write_queries("docvqa", None, rows)
    logger.info(f"DocVQA prepared: {len(rows)} queries, {len(copied)} images copied")
    return dataset_status("docvqa")


# ── Own held-out corpus slice ─────────────────────────────────────────────

def prepare_own_corpus(queries_jsonl_path: str, progress_cb=None) -> dict:
    """
    Registers a manually authored held-out query set (per Data Guide Sec.5).
    Contexts are assumed to already live in corpus/files/ (this is what makes
    the "real Indian government/agriculture use case" claim credible) — this
    function only validates and copies the queries.jsonl into eval/own_corpus/.
    Each row must have at minimum {"question": ..., "gold_answer": ...};
    "gold_sources" is optional (Recall@k / MRR are skipped for rows without it).
    """
    src = Path(queries_jsonl_path)
    if not src.exists():
        raise FileNotFoundError(f"{queries_jsonl_path} not found")

    rows = []
    with src.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if "question" not in item or "gold_answer" not in item:
                raise ValueError(f"Row {i} missing required 'question'/'gold_answer' field")
            item.setdefault("id", f"own_{i}")
            item.setdefault("gold_sources", [])
            item.setdefault("lang", "en")
            rows.append(item)
            if progress_cb:
                progress_cb(i + 1, -1, f"own_corpus validate {i+1}")

    _write_queries("own_corpus", None, rows)
    logger.info(f"own_corpus registered: {len(rows)} hand-written queries")
    return dataset_status("own_corpus")


# ── Unified dispatch ───────────────────────────────────────────────────────

def prepare(dataset: str, limit: int = None, lang: str = "hi",
            source_file: str = None, image_dir: str = None, json_path: str = None,
            queries_jsonl_path: str = None, progress_cb=None) -> dict:
    if dataset == "hotpotqa":
        return prepare_hotpotqa(limit=limit, source_file=source_file, progress_cb=progress_cb)
    if dataset == "musique":
        return prepare_musique(limit=limit, source_file=source_file, progress_cb=progress_cb)
    if dataset == "indicqa":
        return prepare_indicqa(lang=lang, limit=limit, progress_cb=progress_cb)
    if dataset == "docvqa":
        if not image_dir or not json_path:
            raise ValueError("docvqa requires image_dir and json_path (registration-gated dataset, no auto-download)")
        return prepare_docvqa(image_dir=image_dir, json_path=json_path, limit=limit, progress_cb=progress_cb)
    if dataset == "own_corpus":
        if not queries_jsonl_path:
            raise ValueError("own_corpus requires queries_jsonl_path pointing at a hand-written queries.jsonl")
        return prepare_own_corpus(queries_jsonl_path, progress_cb=progress_cb)
    raise ValueError(f"Unknown dataset '{dataset}'. Choose from {KNOWN_DATASETS}")


# ── Corpus push / cleanup ──────────────────────────────────────────────────

def push_contexts(dataset: str, lang: str = None) -> list:
    """
    Copy eval/<dataset>/contexts/* into corpus/files/research_eval/<dataset>/
    so the platform's existing auto-ingest watcher picks them up. Idempotent —
    re-running just re-copies (files are content-addressed on ingest, so
    duplicates are skipped by corpus.store.add_document).
    """
    cdir = contexts_dir(dataset, lang)
    if not cdir.exists():
        raise FileNotFoundError(f"No contexts prepared for '{dataset}' yet — call prepare() first.")
    target = corpus_target_dir(dataset, lang)
    target.mkdir(parents=True, exist_ok=True)
    copied = []
    for f in cdir.glob("*"):
        if f.is_file():
            dest = target / f.name
            if not dest.exists():
                shutil.copy2(f, dest)
            copied.append(str(dest))
    return copied


def remove_pushed_contexts(dataset: str, lang: str = None) -> int:
    """Remove a dataset's copied context files from corpus/files/research_eval/."""
    target = corpus_target_dir(dataset, lang)
    if not target.exists():
        return 0
    n = len(list(target.glob("*")))
    shutil.rmtree(target)
    return n


def reset_corpus_index() -> dict:
    """
    Wipe corpus/data/{corpus.db,embeddings.npy,faiss.index} — the documented
    reset procedure from README.md. Destructive: only call this when the
    caller has explicitly opted into isolating a single-dataset benchmark run
    (see Data Guide Sec. 'Practical sequencing', step 4).
    """
    data_dir = GCP_ROOT / "corpus" / "data"
    removed = []
    for name in ("corpus.db", "embeddings.npy", "faiss.index"):
        p = data_dir / name
        if p.exists():
            p.unlink()
            removed.append(str(p))
    return {"removed": removed}


_WINDOWS_INVALID_CHARS = '<>:"/\\|?*'


def _safe_name(title: str) -> str:
    """Sanitises a document title into a filename that's valid on Windows
    (which forbids <>:"/\\|?* and trailing dots/spaces) as well as
    POSIX filesystems. HotpotQA/MuSiQue titles routinely contain '?', ':',
    and other punctuation (e.g. "Haven't You Heard? I'm Sakamoto")."""
    name = title.strip().replace(" ", "_")
    for ch in _WINDOWS_INVALID_CHARS:
        name = name.replace(ch, "")
    # Control characters (rare, but also invalid on Windows)
    name = "".join(c for c in name if ord(c) >= 32)
    name = name.rstrip(". ")  # Windows disallows trailing dots/spaces
    name = name[:80].strip("_")
    return name or "untitled"
