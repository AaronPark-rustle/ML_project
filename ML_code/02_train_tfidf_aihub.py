from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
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

ROOT = Path.cwd()

TRAIN_PATH = ROOT / "processed" / "aihub_train_no_politics.csv"
VAL_PATH = ROOT / "processed" / "aihub_val_no_politics.csv"

OUT_DIR = ROOT / "outputs_tfidf_aihub"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = OUT_DIR / "tfidf_linearsvc_aihub_no_politics.joblib"

LABEL_NAMES = {
    0: "Reliable News",
    2: "Headline Clickbait",
    3: "Body Clickbait",
}

LABEL_ORDER = [0, 2, 3]


# =========================
# 2. Load data
# =========================

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)

train_df = train_df.dropna(subset=["text", "label"]).copy()
val_df = val_df.dropna(subset=["text", "label"]).copy()

train_df["text"] = train_df["text"].astype(str)
val_df["text"] = val_df["text"].astype(str)

train_df["label"] = train_df["label"].astype(int)
val_df["label"] = val_df["label"].astype(int)

# 너무 짧은 기사 제거
train_df = train_df[train_df["text"].str.len() >= 20].copy()
val_df = val_df[val_df["text"].str.len() >= 20].copy()

print("[INFO] Train shape:", train_df.shape)
print("[INFO] Validation shape:", val_df.shape)

print("\n[INFO] Train label distribution")
print(train_df["label"].map(LABEL_NAMES).value_counts())

print("\n[INFO] Validation label distribution")
print(val_df["label"].map(LABEL_NAMES).value_counts())

print("\n[INFO] Train label x domain")
print(pd.crosstab(train_df["label"].map(LABEL_NAMES), train_df["domain_code"]))

print("\n[INFO] Validation label x domain")
print(pd.crosstab(val_df["label"].map(LABEL_NAMES), val_df["domain_code"]))


# =========================
# 3. TF-IDF + LinearSVC model
# =========================

"""
Why word + char TF-IDF?

- word TF-IDF captures meaningful words and phrases.
- char TF-IDF is useful for Korean text because spacing and morphology can vary.
- LinearSVC is faster and stronger than Logistic Regression for high-dimensional TF-IDF features.
"""

features = TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 2),
    max_features=100000,
    min_df=2,
    sublinear_tf=True
)

model = Pipeline([
    ("features", features),
    (
        "clf",
        LinearSVC(
            class_weight="balanced",
            random_state=42,
            max_iter=5000
        )
    )
])


# =========================
# 4. Train
# =========================

print("\n[INFO] Training TF-IDF + LinearSVC baseline...")
model.fit(train_df["text"], train_df["label"])
print("[INFO] Training finished.")

try:
    joblib.dump(model, MODEL_PATH)
    print("[INFO] Saved model:", MODEL_PATH)
except Exception as e:
    print("[WARN] Model saving failed, but training was completed.")
    print("[WARN] Save error:", repr(e))
    print("[WARN] Continue to evaluation without saving the model.")


# =========================
# 5. Evaluation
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

    target_names = [LABEL_NAMES[i] for i in LABEL_ORDER]

    report_text = classification_report(
        y_true,
        y_pred,
        labels=LABEL_ORDER,
        target_names=target_names,
        digits=4
    )

    print("\nClassification Report")
    print(report_text)

    report_path = OUT_DIR / f"{split_name.lower()}_classification_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=LABEL_ORDER,
        target_names=target_names,
        digits=4,
        output_dict=True
    )

    report_df = pd.DataFrame(report_dict).T
    report_csv_path = OUT_DIR / f"{split_name.lower()}_classification_report.csv"
    report_df.to_csv(report_csv_path, encoding="utf-8-sig")

    cm = confusion_matrix(y_true, y_pred, labels=LABEL_ORDER)

    cm_df = pd.DataFrame(
        cm,
        index=[LABEL_NAMES[i] for i in LABEL_ORDER],
        columns=[LABEL_NAMES[i] for i in LABEL_ORDER]
    )

    cm_csv_path = OUT_DIR / f"{split_name.lower()}_confusion_matrix.csv"
    cm_df.to_csv(cm_csv_path, encoding="utf-8-sig")

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[LABEL_NAMES[i] for i in LABEL_ORDER]
    )

    fig, ax = plt.subplots(figsize=(9, 7))
    disp.plot(ax=ax, xticks_rotation=30)
    plt.title(f"{split_name} Confusion Matrix")
    plt.tight_layout()

    cm_png_path = OUT_DIR / f"{split_name.lower()}_confusion_matrix.png"
    plt.savefig(cm_png_path, dpi=200)
    plt.close()

    print("[INFO] Saved report txt:", report_path)
    print("[INFO] Saved report csv:", report_csv_path)
    print("[INFO] Saved confusion matrix csv:", cm_csv_path)
    print("[INFO] Saved confusion matrix png:", cm_png_path)

    return {
        "split": split_name,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "samples": len(data),
    }


results = []
results.append(evaluate("Validation", val_df))

results_df = pd.DataFrame(results)
summary_path = OUT_DIR / "tfidf_aihub_summary_metrics.csv"
results_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

print("\n[INFO] Summary")
print(results_df)
print("[INFO] Saved summary:", summary_path)


# =========================
# 6. Domain-wise evaluation
# =========================

domain_results = []

print("\n========== Domain-wise Validation Evaluation ==========")

for domain, sub in val_df.groupby("domain_code"):
    if len(sub) < 10:
        continue

    y_true = sub["label"]
    y_pred = model.predict(sub["text"])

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
domain_path = OUT_DIR / "domain_wise_metrics.csv"
domain_df.to_csv(domain_path, index=False, encoding="utf-8-sig")

print("\n[INFO] Domain-wise metrics")
print(domain_df)
print("[INFO] Saved domain-wise metrics:", domain_path)