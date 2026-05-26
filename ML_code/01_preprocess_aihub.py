from pathlib import Path
import zipfile
import json
import re
import hashlib
from collections import Counter

import pandas as pd
from tqdm import tqdm


# =========================
# Path setting
# =========================

ROOT = Path.cwd()

BASE = ROOT / "146.낚시성 기사 탐지 데이터" / "01-1.정식개방데이터"

TRAIN_LABEL = BASE / "Training" / "02.라벨링데이터"
VAL_LABEL = BASE / "Validation" / "02.라벨링데이터"

OUT_DIR = ROOT / "processed"
OUT_DIR.mkdir(exist_ok=True)

OUT_MASTER = OUT_DIR / "aihub_master_no_politics.csv"
OUT_TRAIN = OUT_DIR / "aihub_train_no_politics.csv"
OUT_VAL = OUT_DIR / "aihub_val_no_politics.csv"


# =========================
# Config
# =========================

# 빠른 테스트: 1000 또는 3000
# 최종 전체 전처리: None
MAX_PER_ZIP = 3000

# 정치 분야 제외
# PO = Politics
EXCLUDE_DOMAINS = {"PO"}

LABEL_NAMES = {
    0: "Reliable News",
    2: "Headline Clickbait",
    3: "Body Clickbait",
}


# =========================
# Utility functions
# =========================

def clean_text(text):
    if text is None:
        return ""

    text = str(text)

    # URL / HTML / 이메일 제거
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[\w\.-]+@[\w\.-]+\.\w+", " ", text)

    # 공백 정리
    text = re.sub(r"\s+", " ", text).strip()

    return text


def make_id(source, news_id, title, body):
    raw = f"{source}::{news_id}::{title}::{body}"
    return hashlib.md5(raw.encode("utf-8", errors="ignore")).hexdigest()


def get_domain_from_filename(filename):
    # 예: TL_Part1_Clickbait_Auto_EC.zip -> EC
    stem = Path(filename).stem
    parts = stem.split("_")
    return parts[-1] if parts else ""


def infer_label_from_filename(filename):
    name = filename.lower()

    is_part1 = "part1" in name
    is_part2 = "part2" in name
    is_nonclickbait = "nonclickbait" in name
    is_clickbait = "clickbait" in name and not is_nonclickbait

    if is_nonclickbait:
        return 0

    if is_clickbait and is_part1:
        return 2

    if is_clickbait and is_part2:
        return 3

    return None


def infer_part_from_filename(filename):
    name = filename.lower()

    if "part1" in name:
        return "P1"

    if "part2" in name:
        return "P2"

    return ""


def read_json_objects_from_zip(zip_path, limit=None):
    rows = []

    with zipfile.ZipFile(zip_path, "r") as z:
        json_names = [n for n in z.namelist() if n.lower().endswith(".json")]

        if limit is not None:
            json_names = json_names[:limit]

        for name in json_names:
            try:
                with z.open(name) as f:
                    raw = f.read()

                try:
                    obj = json.loads(raw.decode("utf-8"))
                except UnicodeDecodeError:
                    obj = json.loads(raw.decode("cp949"))

                rows.append(obj)

            except Exception as e:
                print(f"[WARN] Failed to read {zip_path.name}:{name} / {e}")

    return rows


def find_labeled_body(labeled_info):
    """
    AIHub Part2 Body Clickbait의 변형 본문 추출.

    Part2 라벨링 데이터 구조:
    labeledDataInfo.processSentenceInfo = [
        {
            "sentenceNo": ...,
            "sentenceContent": "...",
            "subjectConsistencyYn": "Y" or "N"
        },
        ...
    ]

    주의:
    - subjectConsistencyYn은 정답 힌트이므로 모델 입력에 넣지 않음.
    - sentenceContent만 이어붙여 body로 사용.
    """
    if not isinstance(labeled_info, dict):
        return ""

    process_sentences = labeled_info.get("processSentenceInfo")

    if isinstance(process_sentences, list):
        parts = []

        for item in process_sentences:
            if isinstance(item, dict):
                sent = item.get("sentenceContent", "")
                if isinstance(sent, str) and sent.strip():
                    parts.append(sent.strip())

        if parts:
            return clean_text(" ".join(parts))

    return ""


def extract_row(obj, zip_name, split, counters):
    source_info = obj.get("sourceDataInfo", {})
    labeled_info = obj.get("labeledDataInfo", {})

    label = infer_label_from_filename(zip_name)
    if label is None:
        counters["skipped_unknown_label"] += 1
        return None

    domain_code = get_domain_from_filename(zip_name)

    # 정치 분야 제외
    if domain_code in EXCLUDE_DOMAINS:
        counters[f"excluded_domain_{domain_code}"] += 1
        return None

    part_from_file = infer_part_from_filename(zip_name)

    news_id = source_info.get("newsID", "")
    category = source_info.get("newsCategory", "")
    subcategory = source_info.get("newsSubcategory", "")

    part_num = source_info.get("partNum", part_from_file)
    use_type = source_info.get("useType", "")
    process_type = source_info.get("processType", "")
    process_pattern = source_info.get("processPattern", "")
    process_level = source_info.get("processLevel", "")

    original_title = clean_text(source_info.get("newsTitle", ""))
    original_body = clean_text(source_info.get("newsContent", ""))

    # Part1 제목 낚시: 변형 제목
    new_title = clean_text(labeled_info.get("newTitle", ""))

    # Part2 본문 낚시: 변형 본문
    labeled_body = find_labeled_body(labeled_info)

    title = original_title
    body = original_body

    title_source = "sourceDataInfo.newsTitle"
    body_source = "sourceDataInfo.newsContent"

    title_changed = False
    body_changed = False

    # 2: Headline Clickbait
    if label == 2 and new_title:
        title = new_title
        body = original_body
        title_source = "labeledDataInfo.newTitle"
        body_source = "sourceDataInfo.newsContent"
        title_changed = True
        counters["headline_clickbait_new_title_used"] += 1

    # 3: Body Clickbait
    elif label == 3 and labeled_body:
        title = original_title
        body = labeled_body
        title_source = "sourceDataInfo.newsTitle"
        body_source = "labeledDataInfo.processSentenceInfo"
        body_changed = True
        counters["body_clickbait_process_sentence_used"] += 1

    elif label == 3 and not labeled_body:
        counters["body_clickbait_process_sentence_missing"] += 1

    # 0: Reliable News
    elif label == 0:
        counters["reliable_original_used"] += 1

    if len(title) + len(body) < 30:
        counters["skipped_too_short"] += 1
        return None

    text = f"[TITLE] {title} [BODY] {body}"

    return {
        "id": make_id("AIHub", news_id, title, body),
        "news_id": news_id,
        "title": title,
        "body": body,
        "text": text,
        "label": label,
        "label_name": LABEL_NAMES[label],
        "language": "ko",
        "source": "AIHub",
        "split_original": split,
        "domain_code": domain_code,
        "category": category,
        "subcategory": subcategory,
        "part_num": part_num,
        "use_type": use_type,
        "process_type": process_type,
        "process_pattern": process_pattern,
        "process_level": process_level,
        "zip_name": zip_name,
        "title_source": title_source,
        "body_source": body_source,
        "title_changed": title_changed,
        "body_changed": body_changed,
    }


def process_label_folder(folder, split):
    all_rows = []
    counters = Counter()

    zip_files = sorted(folder.rglob("*.zip"))

    print(f"\n[{split}] label zip files:", len(zip_files))

    for zip_path in tqdm(zip_files, desc=f"Processing {split}"):
        label = infer_label_from_filename(zip_path.name)
        domain = get_domain_from_filename(zip_path.name)

        if label is None:
            counters["zip_skipped_unknown_label"] += 1
            continue

        if domain in EXCLUDE_DOMAINS:
            counters[f"zip_excluded_domain_{domain}"] += 1
            continue

        json_objs = read_json_objects_from_zip(zip_path, limit=MAX_PER_ZIP)

        for obj in json_objs:
            row = extract_row(obj, zip_path.name, split, counters)
            if row is not None:
                all_rows.append(row)

    df = pd.DataFrame(all_rows)

    print(f"\n[{split}] counters:")
    for k, v in counters.items():
        print(f"{k}: {v}")

    return df


def main():
    print("ROOT:", ROOT)
    print("BASE:", BASE)
    print("BASE exists:", BASE.exists())

    print("TRAIN_LABEL:", TRAIN_LABEL, TRAIN_LABEL.exists())
    print("VAL_LABEL:", VAL_LABEL, VAL_LABEL.exists())

    if not TRAIN_LABEL.exists() or not VAL_LABEL.exists():
        raise FileNotFoundError("AIHub label folder path is wrong. Check BASE path.")

    train_df = process_label_folder(TRAIN_LABEL, "train")
    val_df = process_label_folder(VAL_LABEL, "validation")

    df = pd.concat([train_df, val_df], ignore_index=True)

    before = len(df)
    df = df.drop_duplicates(subset=["id"]).copy()
    after = len(df)

    print("\nDrop duplicates:", before, "->", after)

    train_df = df[df["split_original"] == "train"].copy()
    val_df = df[df["split_original"] == "validation"].copy()

    df.to_csv(OUT_MASTER, index=False, encoding="utf-8-sig")
    train_df.to_csv(OUT_TRAIN, index=False, encoding="utf-8-sig")
    val_df.to_csv(OUT_VAL, index=False, encoding="utf-8-sig")

    print("\nSaved:")
    print(OUT_MASTER)
    print(OUT_TRAIN)
    print(OUT_VAL)

    print("\nMaster shape:", df.shape)

    print("\nLabel distribution:")
    print(df["label_name"].value_counts())

    print("\nLabel x title_source:")
    print(pd.crosstab(df["label_name"], df["title_source"]))

    print("\nLabel x body_source:")
    print(pd.crosstab(df["label_name"], df["body_source"]))

    print("\nLabel x title_changed:")
    print(pd.crosstab(df["label_name"], df["title_changed"]))

    print("\nLabel x body_changed:")
    print(pd.crosstab(df["label_name"], df["body_changed"]))

    print("\nLabel x domain:")
    print(pd.crosstab(df["label_name"], df["domain_code"]))

    print("\nLabel x split:")
    print(pd.crosstab(df["label_name"], df["split_original"]))

    print("\nDomain counts:")
    print(df["domain_code"].value_counts())

    print("\nSample:")
    sample_cols = [
        "title",
        "label",
        "label_name",
        "domain_code",
        "part_num",
        "use_type",
        "process_type",
        "zip_name",
    ]
    print(df[sample_cols].head(10))


if __name__ == "__main__":
    main()