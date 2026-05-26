from pathlib import Path
import zipfile
import json
from pprint import pprint

ROOT = Path.cwd()
BASE = ROOT / "146.낚시성 기사 탐지 데이터" / "01-1.정식개방데이터"
LABEL_DIR = BASE / "Training" / "02.라벨링데이터"

# Part2 Clickbait 라벨 zip 하나 찾기
zip_files = sorted(LABEL_DIR.rglob("*Part2_Clickbait*.zip"))

print("Part2 Clickbait zip count:", len(zip_files))

target_zip = zip_files[0]
print("Target zip:", target_zip)

with zipfile.ZipFile(target_zip, "r") as z:
    json_names = [n for n in z.namelist() if n.lower().endswith(".json")]
    print("json count:", len(json_names))
    print("first json:", json_names[0])

    with z.open(json_names[0]) as f:
        raw = f.read()

    try:
        obj = json.loads(raw.decode("utf-8"))
    except UnicodeDecodeError:
        obj = json.loads(raw.decode("cp949"))

print("\nTop-level keys:")
print(obj.keys())

print("\nsourceDataInfo keys:")
print(obj["sourceDataInfo"].keys())

print("\nlabeledDataInfo keys:")
print(obj["labeledDataInfo"].keys())

print("\nFull labeledDataInfo sample:")
pprint(obj["labeledDataInfo"], width=120)

print("\nFull sourceDataInfo sample:")
pprint(obj["sourceDataInfo"], width=120)