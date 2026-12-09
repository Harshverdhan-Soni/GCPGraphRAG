import os, urllib.request, json

os.makedirs("eval\\indicqa", exist_ok=True)

# Raw JSON files are at huggingface.co/datasets/ai4bharat/IndicQA/resolve/main/data/
HF_BASE = "https://huggingface.co/datasets/ai4bharat/IndicQA/resolve/main/data"

for lang in ["bn", "ta", "te", "as"]:
    url = f"{HF_BASE}/indicqa.{lang}.json"
    out = os.path.join("eval", "indicqa", f"indicqa_{lang}_dev.json")
    print(f"Downloading IndicQA {lang} from {url}")
    try:
        urllib.request.urlretrieve(url, out)
        # Count QAs
        raw = json.load(open(out, encoding="utf-8"))
        n = sum(len(p["qas"]) for a in raw["data"] for p in a["paragraphs"])
        print(f"  IndicQA {lang}: {n} QA pairs saved -> {out}")
    except Exception as e:
        print(f"  IndicQA {lang} FAILED: {e}")
