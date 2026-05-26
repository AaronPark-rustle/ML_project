from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from scipy.sparse import hstack, csr_matrix


ROOT = Path.cwd()

TRAIN_PATH = ROOT / "processed" / "aihub_train_no_politics.csv"
VAL_PATH = ROOT / "processed" / "aihub_val_no_politics.csv"

OUT_DIR = ROOT / "outputs_tfidf_feature_aihub"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LABEL_NAMES = {
    0: "Reliable News",
    2: "Headline Clickbait",
    3: "Body Clickbait",
}
LABEL_ORDER = [0, 2, 3]


def split_sentences(text):
    text = str(text)
    # 한국어 기사 기준 단순 문장 분리
    parts = re.split(r"(?<=[.!?。])\s+|[\n\r]+", text)
    return [p.strip() for p in parts if p.strip()]


def get_body_head(text, n=5):
    sents = split_sentences(text)
    return " ".join(sents[:n])


def get_body_tail(text, n=5):
    sents = split_sentences(text)
    return " ".join(sents[-n:])


def make_numeric_features(df):
    title = df["title"].fillna("").astype(str)
    body = df["body"].fillna("").astype(str)

    title_len = title.str.len()
    body_len = body.str.len()

    sentence_count = body.apply(lambda x: len(split_sentences(x)))
    q_count = title.str.count(r"\?")
    ex_count = title.str.count(r"!")
    quote_count = title.str.count(r"[\"'‘’“”]")
    digit_count = title.str.count(r"\d")
    comma_count = title.str.count(r",")

    # 0 division 방지
    title_body_ratio = title_len / (body_len + 1)

    arr = np.vstack([
        title_len,
        body_len,
        sentence_count,
        q_count,
        ex_count,
        quote_count,
        digit_count,
        comma_count,
        title_body_ratio,
    ]).T

    return arr


class FeatureExtractor:
    def __init__(self):
        self.title_vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            max_features=50000,
            min_df=2,
            sublinear_tf=True
        )
        self.body_vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            max_features=80000,
            min_df=2,
            sublinear_tf=True
        )
        self.body_head_vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            max_features=30000,
            min_df=2,
            sublinear_tf=True
        )
        self.body_tail_vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            max_features=30000,
            min_df=2,
            sublinear_tf=True
        )
        self.scaler = StandardScaler(with_mean=False)

    def fit_transform(self, df):
        title = df["title"].fillna("").astype(str)
        body = df["body"].fillna("").astype(str)
        body_head = body.apply(get_body_head)
        body_tail = body.apply(get_body_tail)

        X_title = self.title_vec.fit_transform(title)
        X_body = self.body_vec.fit_transform(body)
        X_head = self.body_head_vec.fit_transform(body_head)
        X_tail = self.body_tail_vec.fit_transform(body_tail)

        X_num = csr_matrix(self.scaler.fit_transform(make_numeric_features(df)))

        return hstack([X_title, X_body, X_head, X_tail, X_num])

    def transform(self, df):
        title = df["title"].fillna("").astype(str)
        body = df["body"].fillna("").astype(str)
        body_head = body.apply(get_body_head)
        body_tail = body.apply(get_body_tail)

        X_title = self.title_vec.transform(title)
        X_body = self.body_vec.transform(body)
        X_head = self.body_head_vec.transform(body_head)
        X_tail = self.body_tail_vec.transform(body_tail)

        X_num = csr_matrix(self.scaler.transform(make_numeric_features(df)))

        return hstack([X_title, X_body, X_head, X_tail, X_num])


def evaluate(split_name, model, extractor, data):
    X = extractor.transform(data)
    y_true = data["label"].astype(int)
    y_pred = model.predict(X)

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    weighted_f1 = f1_score(y_true, y_pred, average="weighted")

    print(f"\n========== {split_name} ==========")
    print(f"Accuracy   : {acc:.4f}")
    print(f"Macro-F1   : {macro_f1:.4f}")
    print(f"Weighted-F1: {weighted_f1:.4f}")

    target_names = [LABEL_NAMES[i] for i in LABEL_ORDER]

    report_text = classification_report(
        y_true,
        y_pred,
        labels=LABEL_ORDER,
        target_names=target_names,
        digits=4
    )

    print(report_text)

    with open(OUT_DIR / f"{split_name.lower()}_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=LABEL_ORDER,
        target_names=target_names,
        digits=4,
        output_dict=True
    )
    pd.DataFrame(report_dict).T.to_csv(
        OUT_DIR / f"{split_name.lower()}_classification_report.csv",
        encoding="utf-8-sig"
    )

    cm = confusion_matrix(y_true, y_pred, labels=LABEL_ORDER)
    cm_df = pd.DataFrame(
        cm,
        index=[LABEL_NAMES[i] for i in LABEL_ORDER],
        columns=[LABEL_NAMES[i] for i in LABEL_ORDER]
    )
    cm_df.to_csv(OUT_DIR / f"{split_name.lower()}_confusion_matrix.csv", encoding="utf-8-sig")

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[LABEL_NAMES[i] for i in LABEL_ORDER]
    )
    fig, ax = plt.subplots(figsize=(9, 7))
    disp.plot(ax=ax, xticks_rotation=30)
    plt.title(f"{split_name} Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"{split_name.lower()}_confusion_matrix.png", dpi=200)
    plt.close()

    return {
        "split": split_name,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "samples": len(data),
    }


def main():
    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)

    train_df = train_df.dropna(subset=["title", "body", "label"]).copy()
    val_df = val_df.dropna(subset=["title", "body", "label"]).copy()

    train_df["label"] = train_df["label"].astype(int)
    val_df["label"] = val_df["label"].astype(int)

    print("[INFO] Train shape:", train_df.shape)
    print("[INFO] Validation shape:", val_df.shape)

    print("\n[INFO] Train label distribution")
    print(train_df["label_name"].value_counts())

    print("\n[INFO] Validation label distribution")
    print(val_df["label_name"].value_counts())

    print("\n[INFO] Train label x domain")
    print(pd.crosstab(train_df["label_name"], train_df["domain_code"]))

    print("\n[INFO] Validation label x domain")
    print(pd.crosstab(val_df["label_name"], val_df["domain_code"]))

    extractor = FeatureExtractor()

    print("\n[INFO] Extracting features...")
    X_train = extractor.fit_transform(train_df)
    y_train = train_df["label"].astype(int)

    print("[INFO] X_train shape:", X_train.shape)

    model = LinearSVC(
    class_weight="balanced",
    random_state=42,
    max_iter=5000
)

    print("\n[INFO] Training LinearSVC...")
    model.fit(X_train, y_train)
    print("[INFO] Training finished.")

    results = []
    results.append(evaluate("Validation", model, extractor, val_df))

    results_df = pd.DataFrame(results)
    results_df.to_csv(
        OUT_DIR / "tfidf_feature_summary_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n[INFO] Summary")
    print(results_df)

    print("\n========== Domain-wise Validation Evaluation ==========")

    domain_results = []
    for domain, sub in val_df.groupby("domain_code"):
        if len(sub) < 10:
            continue

        X_sub = extractor.transform(sub)
        y_true = sub["label"].astype(int)
        y_pred = model.predict(X_sub)

        acc = accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(y_true, y_pred, average="macro")

        print(f"\nDomain: {domain}")
        print(f"Samples : {len(sub)}")
        print(f"Accuracy: {acc:.4f}")
        print(f"Macro-F1: {macro_f1:.4f}")

        domain_results.append({
            "domain": domain,
            "samples": len(sub),
            "accuracy": acc,
            "macro_f1": macro_f1,
        })

    domain_df = pd.DataFrame(domain_results)
    domain_df.to_csv(OUT_DIR / "domain_wise_metrics.csv", index=False, encoding="utf-8-sig")

    print("\n[INFO] Domain-wise metrics")
    print(domain_df)


if __name__ == "__main__":
    main()