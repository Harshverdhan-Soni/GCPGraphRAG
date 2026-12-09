# Getting Benchmark Data Into GCP-GraphRAG for Evaluation

## The core idea

Your platform auto-ingests anything dropped into `corpus/files/`. Benchmarks like HotpotQA or IndicQA come as **(context, question, answer)** triples. You need to split each triple:

- **Context → goes into `corpus/files/`** (becomes your vector DB / evidence graph, exactly like a real document)
- **Question + gold answer → kept in a separate `eval/` folder**, never ingested — this is your held-out test set

Then you query your own running API with each question and score the response against the gold answer. This is the standard way to benchmark any RAG system against public QA datasets.

---

## 1. HotpotQA (multi-hop, English) — tests RQ1, RQ3

- **Source:** https://hotpotqa.github.io/ — download links are on that page (`hotpot_train_v1.1.json`, `hotpot_dev_distractor_v1.json`, `hotpot_dev_fullwiki_v1.json`)
- **Use the `dev_distractor` split** for evaluation — it gives you the exact supporting-fact paragraphs alongside distractor paragraphs, which is ideal because it lets you test whether GCP correctly prunes distractors out.
- **Format:** each item has `question`, `answer`, `context` (list of `[title, [sentences]]`), and `supporting_facts` (which sentences are actually needed).

## 2. MuSiQue (harder multi-hop, English) — alternative/supplement to HotpotQA

- **Source:** https://github.com/StonyBrookNLP/musique — dataset download link is in that repo's README (hosted on Google Drive/Zenodo, linked from the repo)
- Same general shape as HotpotQA: paragraphs + question + answer + supporting evidence indices.

## 3. IndicQA (multilingual — Hindi, Bengali, Tamil, Telugu, Assamese, etc.) — tests RQ5

- **Source:** https://huggingface.co/datasets/ai4bharat/IndicQA
- Per-language configs, e.g. `indicqa.hi`, `indicqa.bn`, `indicqa.ta`, `indicqa.te`, `indicqa.as` — matches your platform's supported languages almost exactly.
- **Format:** `context`, `question`, `answers` (list with `text` and `answer_start`).
- Load with the `datasets` library:
  ```python
  from datasets import load_dataset
  ds = load_dataset("ai4bharat/IndicQA", "indicqa.hi")
  ```

## 4. DocVQA (multimodal — scanned document images) — tests RQ5 cross-modal claim

- **Source:** https://www.docvqa.org/ (Robust Reading Competition site — registration required for the full set, but the sample/dev set is downloadable directly)
- Gives you scanned document images + questions + answers — feed the images through your existing OCR ingestion path exactly as a real scanned circular would go through.

## 5. Your own held-out corpus slice

- Take a portion of what's already auto-ingesting into your watch folder (making sure it contains **no sensitive/PII data** — use only public-domain circulars, sample forms, etc.)
- Hold it out from any "training"/tuning of your α/β/γ weights, and **manually write 20–40 questions with verified gold answers** against it. This is labor-intensive but is what makes the "real Indian government/agriculture use case" claim credible rather than just architectural.

---

## Folder structure to use

```
GCPGraphRAG/
├── gcp_graphrag/
│   └── corpus/
│       └── files/              ← existing auto-ingest watch folder (contexts go here)
└── eval/
    ├── hotpotqa/
    │   ├── contexts/           ← paragraph .txt files (ingested)
    │   └── queries.jsonl       ← {"question": ..., "gold_answer": ..., "gold_sources": [...]}
    ├── indicqa_hi/
    │   ├── contexts/
    │   └── queries.jsonl
    ├── docvqa/
    │   ├── contexts/           ← images (ingested via OCR path)
    │   └── queries.jsonl
    └── own_corpus/
        └── queries.jsonl       ← contexts already live in corpus/files/
```

Keep `eval/` **outside** the watch folder so nothing there gets auto-ingested by accident — only the `contexts/` subfolders get copied into `corpus/files/` deliberately, once, before a run.

---

## Minimal conversion script (HotpotQA example)

```python
import json, os

os.makedirs("eval/hotpotqa/contexts", exist_ok=True)
queries = []

with open("hotpot_dev_distractor_v1.json") as f:
    data = json.load(f)

for i, item in enumerate(data):
    # Write each paragraph as its own document (mirrors how your real corpus ingests one file per doc)
    for title, sentences in item["context"]:
        fname = f"eval/hotpotqa/contexts/{title.replace(' ', '_')[:80]}.txt"
        if not os.path.exists(fname):
            with open(fname, "w") as out:
                out.write(" ".join(sentences))

    queries.append({
        "id": item["_id"],
        "question": item["question"],
        "gold_answer": item["answer"],
        "gold_sources": [title for title, _ in item["supporting_facts"]],
    })

with open("eval/hotpotqa/queries.jsonl", "w") as f:
    for q in queries:
        f.write(json.dumps(q) + "\n")
```

Adapt the same pattern for IndicQA (one file per `context`) and DocVQA (copy the image files directly, no text extraction needed since your OCR pipeline does that).

---

## Minimal evaluation harness (calls your own API)

```python
import json, requests
from collections import Counter

BASE = "http://localhost:8000"

def f1_score(pred, gold):
    pred_tokens, gold_tokens = pred.lower().split(), gold.lower().split()
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)

results = []
with open("eval/hotpotqa/queries.jsonl") as f:
    for line in f:
        q = json.loads(line)
        resp = requests.post(f"{BASE}/query", json={"query": q["question"]}).json()
        pred = resp.get("response", "")
        results.append({
            "id": q["id"],
            "f1": f1_score(pred, q["gold_answer"]),
            "tokens_used": resp.get("token_stats", {}).get("total", None),
        })

avg_f1 = sum(r["f1"] for r in results) / len(results)
print(f"Avg F1: {avg_f1:.3f} over {len(results)} queries")

with open("eval/hotpotqa/results.jsonl", "w") as f:
    for r in results:
        f.write(json.dumps(r) + "\n")
```

Extend this with ROUGE-L (`rouge-score` package) and Recall@5 (compare `resp["graph_stats"]` / evidence node sources against `gold_sources`) — your platform already exposes `token_stats`, `graph_stats`, and per-run metrics through the same endpoints your `ReportModal.jsx` uses, so the harness can reuse those fields directly instead of re-deriving them.

---

## Practical sequencing

1. Pick **one** dataset first (HotpotQA dev-distractor is the easiest to get running end-to-end) and get the full loop working: ingest → query → score.
2. Once the harness works, swap in IndicQA and DocVQA — the loop stays the same, only the conversion script changes.
3. Only then run the full ablation grid from the experimental design doc across all datasets — don't build the ablation automation until the single-dataset loop is proven correct.
4. Wipe and rebuild the corpus index between datasets (you already have a documented command for this: `del corpus\data\corpus.db`, `*.npy`, `*.index`, or the Rebuild Index button) so results aren't contaminated across datasets.
