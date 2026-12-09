import gdown, zipfile, os, sys

out = r"eval\musique\musique_v1.0.zip"
os.makedirs("eval\\musique", exist_ok=True)
print("Downloading MuSiQue from Google Drive...")
gdown.download(id="1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h", output=out, quiet=False)
print("Extracting...")
with zipfile.ZipFile(out) as z:
    z.extractall("eval\\musique")
dev = "eval\\musique\\data\\musique_ans_v1.0_dev.jsonl"
if os.path.exists(dev):
    n = sum(1 for _ in open(dev, encoding="utf-8"))
    print("MuSiQue dev lines:", n)
else:
    print("ERROR: dev file not found after extraction:", dev)
    sys.exit(1)
