# 02_train_tfidf_baseline.py

from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


# =========================
# 1. Path setting
# =========================

DATA_PATH = Path("data_processed/news_4class.csv")
OUT_DIR = Path("outputs_tfidf")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = OUT_DIR / "tfidf_logreg_model.joblib"

RANDOM_STATE = 42

LABEL_NAMES = {
    0: "Reliable News",
    1: "Fully Fake News",
    2: "Headline Clickbait",
    3: "Body Clickbait",
}


# =========================
# 2. Load data
# =========================

df = pd.read_csv(DATA_PATH)

df = df.dropna(subset=["text", "label"]).copy()
df["label"] = df["label"].astype(int)
df["text"] = df["text"].astype(str)

# 너무 짧은 기사 제거
df = df[df["text"].str.len() >= 20].copy()

print("[INFO] Dataset shape:", df.shape)
print("\n[INFO] Label distribution")
print(df["label"].map(LABEL_NAMES).value_counts())

print("\n[INFO] Label x language")
print(pd.crosstab(df["label"].map(LABEL_NAMES), df["language"]))


# =========================
# 3. Train / Validation / Test split
# =========================

train_df, temp_df = train_test_split(
    df,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=df["label"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=RANDOM_STATE,
    stratify=temp_df["label"]
)

print("\n[INFO] Split size")
print("Train:", train_df.shape)
print("Val:", val_df.shape)
print("Test:", test_df.shape)


# =========================
# 4. TF-IDF + Logistic Regression model
# =========================

"""
word TF-IDF:
- 영어에는 효과적
- 한국어는 띄어쓰기 품질에 따라 성능 차이 있음

char TF-IDF:
- 한국어/영어 혼합 데이터에서 비교적 안정적
- 오탈자, 접사, 짧은 표현, clickbait 패턴에 강함

그래서 word + char를 함께 사용.
"""

features = FeatureUnion([
    (
        "word_tfidf",
        TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            max_features=100000,
            min_df=2,
            sublinear_tf=True
        )
    ),
    (
        "char_tfidf",
        TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=100000,
            min_df=2,
            sublinear_tf=True
        )
    )
])

model = Pipeline([
    ("features", features),
    (
        "clf",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="saga",
            n_jobs=-1,
            random_state=RANDOM_STATE
        )
    )
])


# =========================
# 5. Train
# =========================

print("\n[INFO] Training TF-IDF baseline...")
model.fit(train_df["text"], train_df["label"])

joblib.dump(model, MODEL_PATH)
print("[INFO] Saved model:", MODEL_PATH)


# =========================
# 6. Evaluation function
# =========================

def evaluate(split_name, data):
    y_true = data["label"]
    y_pred = model.predict(data["text"])

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    weighted_f1 = f1_score(y_true, y_pred, average="weighted")

    print(f"\n========== {split_name} ==========")
    print(f"Accuracy   : {acc:.4f}")
    print(f"Macro-F1   : {macro_f1:.4f}")
    print(f"Weighted-F1: {weighted_f1:.4f}")

    report = classification_report(
        y_true,
        y_pred,
        target_names=[LABEL_NAMES[i] for i in sorted(LABEL_NAMES.keys())],
        digits=4,
        output_dict=True
    )

    report_df = pd.DataFrame(report).T
    report_path = OUT_DIR / f"{split_name.lower()}_classification_report.csv"
    report_df.to_csv(report_path, encoding="utf-8-sig")

    print("\nClassification Report")
    print(pd.DataFrame(report).T)

    # Confusion Matrix 저장
    cm = confusion_matrix(y_true, y_pred, labels=sorted(LABEL_NAMES.keys()))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[LABEL_NAMES[i] for i in sorted(LABEL_NAMES.keys())]
    )

    fig, ax = plt.subplots(figsize=(9, 7))
    disp.plot(ax=ax, xticks_rotation=45)
    plt.title(f"{split_name} Confusion Matrix")
    plt.tight_layout()

    cm_path = OUT_DIR / f"{split_name.lower()}_confusion_matrix.png"
    plt.savefig(cm_path, dpi=200)
    plt.close()

    print("[INFO] Saved report:", report_path)
    print("[INFO] Saved confusion matrix:", cm_path)

    return {
        "split": split_name,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }


# =========================
# 7. Evaluate
# =========================

results = []
results.append(evaluate("Validation", val_df))
results.append(evaluate("Test", test_df))

results_df = pd.DataFrame(results)
results_df.to_csv(OUT_DIR / "summary_metrics.csv", index=False, encoding="utf-8-sig")

print("\n[INFO] Summary")
print(results_df)


# =========================
# 8. Per-language evaluation
# =========================

print("\n========== Per-language Test Evaluation ==========")

for lang, sub in test_df.groupby("language"):
    if len(sub) < 10:
        continue

    y_true = sub["label"]
    y_pred = model.predict(sub["text"])

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    print(f"\nLanguage: {lang}")
    print(f"Samples : {len(sub)}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")
    print(classification_report(
        y_true,
        y_pred,
        labels=sorted(sub["label"].unique()),
        digits=4
    ))


# =========================
# 9. Per-source evaluation
# =========================

print("\n========== Per-source Test Evaluation ==========")

for source, sub in test_df.groupby("source"):
    if len(sub) < 10:
        continue

    y_true = sub["label"]
    y_pred = model.predict(sub["text"])

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    print(f"\nSource: {source}")
    print(f"Samples : {len(sub)}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")