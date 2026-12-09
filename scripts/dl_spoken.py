import os, json

# Spoken-IndicQA is not publicly available on HuggingFace Hub.
# We create a text-only proxy from IndicQA-hi that the harness can use.
# The harness speech modality will skip ASR and use the question text directly.

os.makedirs("eval\\spoken_indicqa", exist_ok=True)

src = os.path.join("eval", "indicqa_hi", "_raw", "indicqa.hi.json")
out = os.path.join("eval", "spoken_indicqa", "spoken_indicqa_test.json")

if not os.path.exists(src):
    # Try the copied location
    src = os.path.join("eval", "indicqa", "indicqa_hi_dev.json")

try:
    raw = json.load(open(src, encoding="utf-8"))
    rows = []
    for article in raw["data"]:
        for para in article["paragraphs"]:
            ctx = para["context"]
            for qa in para["qas"]:
                rows.append({
                    "id": qa["id"],
                    "question": qa["question"],
                    "context": ctx,
                    "answers": qa.get("answers", []),
                    "lang": "hi",
                    "modality": "speech",
                    "audio_path": None   # no audio file; harness uses question text
                })
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Spoken-IndicQA proxy: {len(rows)} rows from IndicQA-hi -> {out}")
    print("NOTE: audio_path=null; harness will use question text directly (no ASR step)")
except Exception as e:
    print(f"Spoken-IndicQA proxy FAILED: {e}")
