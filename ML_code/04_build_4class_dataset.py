from pathlib import Path
import re
import hashlib
import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path.cwd()

AIHUB_TRAIN = ROOT / "processed" / "aihub_train_no_politics.csv"
AIHUB_VAL = ROOT / "processed" / "aihub_val_no_politics.csv"

OUT_DIR = ROOT / "processed_4class"
OUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42

LABEL_NAMES = {
    0: "Reliable News",
    1: "Fully Fake News",
    2: "Headline Clickbait",
    3: "Body Clickbait",
}

# 4070 Laptop 기준 첫 최종 실험용.
# 더 강하게 돌리고 싶으면 16000~20000으로 늘려도 됨.
MAX_TRAIN_PER_CLASS = 12000
MAX_VAL_PER_CLASS = 3000


def find_isot_file(filename):
    matches = list(ROOT.rglob(filename))
    matches = [p for p in matches if p.is_file()]

    if not matches:
        raise FileNotFoundError(f"{filename} 파일을 찾지 못했습니다. ISOT 원본 True.csv / Fake.csv 위치를 확인하세요.")

    print(f"[INFO] Found {filename}: {matches[0]}")
    return matches[0]


def clean_text(text):
    if pd.isna(text):
        return ""

    text = str(text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[\w\.-]+@[\w\.-]+\.\w+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def make_id(source, title, body):
    raw = f"{source}::{title}::{body}"
    return hashlib.md5(raw.encode("utf-8", errors="ignore")).hexdigest()


def split_sentences(text):
    text = str(text)
    parts = re.split(r"(?<=[.!?。])\s+|[\n\r]+", text)
    return [p.strip() for p in parts if p.strip()]


def make_body_context(body, head_n=8, tail_n=8):
    """
    BERT 입력 길이 제한 때문에 본문 전체 대신 앞부분 + 뒷부분을 사용.
    Body Clickbait은 후반부에 무관한 문장이 섞일 수 있으므로 tail을 포함.
    """
    sents = split_sentences(body)

    if len(sents) <= head_n + tail_n:
        return " ".join(sents)

    return " ".join(sents[:head_n]) + " [TAIL] " + " ".join(sents[-tail_n:])


def load_aihub():
    if not AIHUB_TRAIN.exists():
        raise FileNotFoundError(f"AIHub train file not found: {AIHUB_TRAIN}")
    if not AIHUB_VAL.exists():
        raise FileNotFoundError(f"AIHub val file not found: {AIHUB_VAL}")

    train = pd.read_csv(AIHUB_TRAIN)
    val = pd.read_csv(AIHUB_VAL)

    train = train.copy()
    val = val.copy()

    train["split"] = "train"
    val["split"] = "val"

    df = pd.concat([train, val], ignore_index=True)

    df["label"] = df["label"].astype(int)
    df["label_name"] = df["label"].map(LABEL_NAMES)
    df["language"] = "ko"
    df["source"] = "AIHub"

    df["title"] = df["title"].fillna("").astype(str)
    df["body"] = df["body"].fillna("").astype(str)

    df["body_context"] = df["body"].apply(make_body_context)
    df["model_text"] = "[TITLE] " + df["title"] + " [BODY] " + df["body_context"]

    return df


def load_isot():
    true_csv = find_isot_file("True.csv")
    fake_csv = find_isot_file("Fake.csv")

    true_df = pd.read_csv(true_csv)
    fake_df = pd.read_csv(fake_csv)

    rows = []

    for _, r in true_df.iterrows():
        title = clean_text(r.get("title", ""))
        body = clean_text(r.get("text", ""))

        if len(title) + len(body) < 30:
            continue

        body_context = make_body_context(body)

        rows.append({
            "id": make_id("ISOT_TRUE", title, body),
            "title": title,
            "body": body,
            "body_context": body_context,
            "model_text": "[TITLE] " + title + " [BODY] " + body_context,
            "label": 0,
            "label_name": LABEL_NAMES[0],
            "language": "en",
            "source": "ISOT",
            "domain_code": str(r.get("subject", "")),
            "category": str(r.get("subject", "")),
            "split": "",
            "title_source": "ISOT.title",
            "body_source": "ISOT.text",
        })

    for _, r in fake_df.iterrows():
        title = clean_text(r.get("title", ""))
        body = clean_text(r.get("text", ""))

        if len(title) + len(body) < 30:
            continue

        body_context = make_body_context(body)

        rows.append({
            "id": make_id("ISOT_FAKE", title, body),
            "title": title,
            "body": body,
            "body_context": body_context,
            "model_text": "[TITLE] " + title + " [BODY] " + body_context,
            "label": 1,
            "label_name": LABEL_NAMES[1],
            "language": "en",
            "source": "ISOT",
            "domain_code": str(r.get("subject", "")),
            "category": str(r.get("subject", "")),
            "split": "",
            "title_source": "ISOT.title",
            "body_source": "ISOT.text",
        })

    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["id"]).copy()

    return df


def sample_per_class(df, n_per_class, split_name):
    sampled = []

    for label, sub in df.groupby("label"):
        n = min(len(sub), n_per_class)
        sampled.append(sub.sample(n=n, random_state=RANDOM_STATE))

    out = pd.concat(sampled, ignore_index=True)
    out = out.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    print(f"\n[{split_name}] sampled label distribution")
    print(out["label_name"].value_counts())

    print(f"\n[{split_name}] label x language")
    print(pd.crosstab(out["label_name"], out["language"]))

    print(f"\n[{split_name}] label x source")
    print(pd.crosstab(out["label_name"], out["source"]))

    return out


def main():
    print("[INFO] Loading AIHub no-politics data...")
    aihub = load_aihub()

    print("[INFO] Loading ISOT data...")
    isot = load_isot()

    isot_train, isot_val = train_test_split(
        isot,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=isot["label"],
    )

    isot_train = isot_train.copy()
    isot_val = isot_val.copy()

    isot_train["split"] = "train"
    isot_val["split"] = "val"

    aihub_train = aihub[aihub["split"] == "train"].copy()
    aihub_val = aihub[aihub["split"] == "val"].copy()

    train = pd.concat([aihub_train, isot_train], ignore_index=True)
    val = pd.concat([aihub_val, isot_val], ignore_index=True)

    train = train.drop_duplicates(subset=["id"]).copy()
    val = val.drop_duplicates(subset=["id"]).copy()

    train["label"] = train["label"].astype(int)
    val["label"] = val["label"].astype(int)

    train["label_name"] = train["label"].map(LABEL_NAMES)
    val["label_name"] = val["label"].map(LABEL_NAMES)

    print("\n[INFO] Full train label distribution")
    print(train["label_name"].value_counts())
    print("\n[INFO] Full train label x language")
    print(pd.crosstab(train["label_name"], train["language"]))

    print("\n[INFO] Full val label distribution")
    print(val["label_name"].value_counts())
    print("\n[INFO] Full val label x language")
    print(pd.crosstab(val["label_name"], val["language"]))

    train_small = sample_per_class(train, MAX_TRAIN_PER_CLASS, "train")
    val_small = sample_per_class(val, MAX_VAL_PER_CLASS, "val")

    train_path = OUT_DIR / "train_4class.csv"
    val_path = OUT_DIR / "val_4class.csv"
    master_path = OUT_DIR / "master_4class.csv"

    train_small.to_csv(train_path, index=False, encoding="utf-8-sig")
    val_small.to_csv(val_path, index=False, encoding="utf-8-sig")

    master = pd.concat([train_small, val_small], ignore_index=True)
    master.to_csv(master_path, index=False, encoding="utf-8-sig")

    print("\n[INFO] Saved:")
    print(train_path)
    print(val_path)
    print(master_path)

    print("\n[INFO] Final train shape:", train_small.shape)
    print("[INFO] Final val shape:", val_small.shape)


if __name__ == "__main__":
    main()