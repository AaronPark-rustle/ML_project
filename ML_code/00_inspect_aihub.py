from pathlib import Path
import zipfile
import json
from pprint import pprint

ROOT = Path.cwd()

BASE = ROOT / "146.낚시성 기사 탐지 데이터" / "01-1.정식개방데이터"

print("BASE:", BASE)
print("BASE exists:", BASE.exists())

TRAIN_SRC = BASE / "Training" / "01.원천데이터"
TRAIN_LAB = BASE / "Training" / "02.라벨링데이터"
VAL_SRC = BASE / "Validation" / "01.원천데이터"
VAL_LAB = BASE / "Validation" / "02.라벨링데이터"


def show_folder(folder, name):
    print(f"\n========== {name} ==========")
    print("path:", folder)
    print("exists:", folder.exists())

    zips = list(folder.rglob("*.zip"))
    print("zip count:", len(zips))

    for z in zips[:10]:
        print(z.name)

    return zips


def normalize_zip_name(name):
    name = name.replace("TS_", "")
    name = name.replace("TL_", "")
    name = name.replace("VS_", "")
    name = name.replace("VL_", "")
    name = name.replace(".zip", "")
    return name


def check_pair(src_folder, lab_folder, split_name):
    src_zips = list(src_folder.rglob("*.zip"))
    lab_zips = list(lab_folder.rglob("*.zip"))

    src_set = {normalize_zip_name(z.name) for z in src_zips}
    lab_set = {normalize_zip_name(z.name) for z in lab_zips}

    print(f"\n========== PAIR CHECK: {split_name} ==========")
    print("source:", len(src_set))
    print("label :", len(lab_set))
    print("matched:", len(src_set & lab_set))
    print("source only:", list(src_set - lab_set)[:10])
    print("label only :", list(lab_set - src_set)[:10])


def read_first_json_from_zip(zip_path):
    print(f"\n========== READ ZIP: {zip_path.name} ==========")

    with zipfile.ZipFile(zip_path, "r") as z:
        names = z.namelist()
        json_names = [n for n in names if n.lower().endswith(".json")]

        print("total files in zip:", len(names))
        print("json files in zip:", len(json_names))
        print("first json files:", json_names[:5])

        if not json_names:
            return None

        first_json = json_names[0]

        with z.open(first_json) as f:
            raw = f.read()

        try:
            obj = json.loads(raw.decode("utf-8"))
        except UnicodeDecodeError:
            obj = json.loads(raw.decode("cp949"))

        return obj


def print_json_structure(obj, title):
    print(f"\n========== JSON STRUCTURE: {title} ==========")

    if obj is None:
        print("No JSON found.")
        return

    print("type:", type(obj))

    if isinstance(obj, dict):
        print("top-level keys:")
        print(list(obj.keys()))

        print("\nshort sample:")
        for k, v in list(obj.items())[:10]:
            print(f"\nKEY: {k}")
            s = str(v)
            print(s[:1000])

    elif isinstance(obj, list):
        print("list length:", len(obj))
        if len(obj) > 0:
            print("first item type:", type(obj[0]))
            print(str(obj[0])[:1500])


def main():
    train_src_zips = show_folder(TRAIN_SRC, "TRAIN SOURCE")
    train_lab_zips = show_folder(TRAIN_LAB, "TRAIN LABEL")
    val_src_zips = show_folder(VAL_SRC, "VALIDATION SOURCE")
    val_lab_zips = show_folder(VAL_LAB, "VALIDATION LABEL")

    check_pair(TRAIN_SRC, TRAIN_LAB, "TRAIN")
    check_pair(VAL_SRC, VAL_LAB, "VALIDATION")

    if train_src_zips:
        src_obj = read_first_json_from_zip(train_src_zips[0])
        print_json_structure(src_obj, "TRAIN SOURCE SAMPLE")

    if train_lab_zips:
        lab_obj = read_first_json_from_zip(train_lab_zips[0])
        print_json_structure(lab_obj, "TRAIN LABEL SAMPLE")


if __name__ == "__main__":
    main()