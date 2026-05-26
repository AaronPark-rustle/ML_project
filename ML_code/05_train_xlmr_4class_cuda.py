from pathlib import Path
import random
import json
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)


ROOT = Path.cwd()

TRAIN_PATH = ROOT / "processed_4class" / "train_4class.csv"
VAL_PATH = ROOT / "processed_4class" / "val_4class.csv"

OUT_DIR = ROOT / "outputs_xlmr_4class"
OUT_DIR.mkdir(exist_ok=True)

MODEL_NAME = "xlm-roberta-base"

LABEL_NAMES = {
    0: "Reliable News",
    1: "Fully Fake News",
    2: "Headline Clickbait",
    3: "Body Clickbait",
}

NUM_LABELS = 4

MAX_LENGTH = 512
BATCH_SIZE = 4
EVAL_BATCH_SIZE = 8
GRAD_ACCUM_STEPS = 4
EPOCHS = 3

LR = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
MAX_GRAD_NORM = 1.0
SEED = 42


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("[INFO] Device:", device)
if torch.cuda.is_available():
    print("[INFO] GPU:", torch.cuda.get_device_name(0))
    print("[INFO] CUDA version:", torch.version.cuda)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


class NewsDataset(Dataset):
    def __init__(self, df, tokenizer, max_length):
        if "model_text" in df.columns:
            self.texts = df["model_text"].fillna("").astype(str).tolist()
        elif "text" in df.columns:
            self.texts = df["text"].fillna("").astype(str).tolist()
        else:
            self.texts = (
                "[TITLE] "
                + df["title"].fillna("").astype(str)
                + " [BODY] "
                + df["body"].fillna("").astype(str)
            ).tolist()

        self.labels = df["label"].astype(int).tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors=None,
        )
        enc = {k: torch.tensor(v, dtype=torch.long) for k, v in enc.items()}
        enc["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return enc


@torch.no_grad()
def evaluate(model, dataloader, df, epoch_name):
    model.eval()

    all_preds = []
    all_labels = []

    total_loss = 0.0
    total_steps = 0

    for batch in tqdm(dataloader, desc=f"Evaluating {epoch_name}"):
        batch = {k: v.to(device) for k, v in batch.items()}

        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            outputs = model(**batch)
            loss = outputs.loss
            logits = outputs.logits

        preds = torch.argmax(logits, dim=-1)

        all_preds.extend(preds.detach().cpu().numpy().tolist())
        all_labels.extend(batch["labels"].detach().cpu().numpy().tolist())

        total_loss += loss.item()
        total_steps += 1

    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted")
    avg_loss = total_loss / max(total_steps, 1)

    print(f"\n========== {epoch_name} ==========")
    print(f"Loss       : {avg_loss:.4f}")
    print(f"Accuracy   : {acc:.4f}")
    print(f"Macro-F1   : {macro_f1:.4f}")
    print(f"Weighted-F1: {weighted_f1:.4f}")

    report_text = classification_report(
        all_labels,
        all_preds,
        labels=[0, 1, 2, 3],
        target_names=[LABEL_NAMES[i] for i in [0, 1, 2, 3]],
        digits=4,
    )

    print(report_text)

    report_dict = classification_report(
        all_labels,
        all_preds,
        labels=[0, 1, 2, 3],
        target_names=[LABEL_NAMES[i] for i in [0, 1, 2, 3]],
        digits=4,
        output_dict=True,
    )

    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1, 2, 3])

    metrics = {
        "epoch": epoch_name,
        "loss": avg_loss,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }

    eval_df = df.copy()
    eval_df["pred"] = all_preds

    language_rows = []
    if "language" in eval_df.columns:
        for lang, sub in eval_df.groupby("language"):
            y_true = sub["label"].astype(int)
            y_pred = sub["pred"].astype(int)

            language_rows.append({
                "language": lang,
                "samples": len(sub),
                "accuracy": accuracy_score(y_true, y_pred),
                "macro_f1": f1_score(y_true, y_pred, average="macro"),
                "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
            })

    source_rows = []
    if "source" in eval_df.columns:
        for source, sub in eval_df.groupby("source"):
            y_true = sub["label"].astype(int)
            y_pred = sub["pred"].astype(int)

            source_rows.append({
                "source": source,
                "samples": len(sub),
                "accuracy": accuracy_score(y_true, y_pred),
                "macro_f1": f1_score(y_true, y_pred, average="macro"),
                "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
            })

    return {
        "metrics": metrics,
        "report_text": report_text,
        "report_dict": report_dict,
        "confusion_matrix": cm,
        "language_rows": language_rows,
        "source_rows": source_rows,
    }


def save_eval_outputs(eval_result, prefix):
    metrics = eval_result["metrics"]

    with open(OUT_DIR / f"{prefix}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    with open(OUT_DIR / f"{prefix}_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(eval_result["report_text"])

    pd.DataFrame(eval_result["report_dict"]).T.to_csv(
        OUT_DIR / f"{prefix}_classification_report.csv",
        encoding="utf-8-sig",
    )

    cm_df = pd.DataFrame(
        eval_result["confusion_matrix"],
        index=[LABEL_NAMES[i] for i in [0, 1, 2, 3]],
        columns=[LABEL_NAMES[i] for i in [0, 1, 2, 3]],
    )
    cm_df.to_csv(OUT_DIR / f"{prefix}_confusion_matrix.csv", encoding="utf-8-sig")

    if eval_result["language_rows"]:
        pd.DataFrame(eval_result["language_rows"]).to_csv(
            OUT_DIR / f"{prefix}_language_wise_metrics.csv",
            index=False,
            encoding="utf-8-sig",
        )

    if eval_result["source_rows"]:
        pd.DataFrame(eval_result["source_rows"]).to_csv(
            OUT_DIR / f"{prefix}_source_wise_metrics.csv",
            index=False,
            encoding="utf-8-sig",
        )


def main():
    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)

    train_df = train_df.dropna(subset=["label"]).copy()
    val_df = val_df.dropna(subset=["label"]).copy()

    train_df["label"] = train_df["label"].astype(int)
    val_df["label"] = val_df["label"].astype(int)

    print("[INFO] Train shape:", train_df.shape)
    print("[INFO] Val shape:", val_df.shape)

    print("\n[INFO] Train label distribution")
    print(train_df["label"].map(LABEL_NAMES).value_counts())

    print("\n[INFO] Val label distribution")
    print(val_df["label"].map(LABEL_NAMES).value_counts())

    if "language" in train_df.columns:
        print("\n[INFO] Train label x language")
        print(pd.crosstab(train_df["label"].map(LABEL_NAMES), train_df["language"]))

        print("\n[INFO] Val label x language")
        print(pd.crosstab(val_df["label"].map(LABEL_NAMES), val_df["language"]))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_dataset = NewsDataset(train_df, tokenizer, MAX_LENGTH)
    val_dataset = NewsDataset(val_df, tokenizer, MAX_LENGTH)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
    )

    model.to(device)

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        print("[INFO] Gradient checkpointing enabled.")

    optimizer = AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    total_update_steps = (len(train_loader) // GRAD_ACCUM_STEPS) * EPOCHS
    warmup_steps = int(total_update_steps * WARMUP_RATIO)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_update_steps,
    )

    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    print("\n[INFO] Training config")
    print("MODEL_NAME:", MODEL_NAME)
    print("MAX_LENGTH:", MAX_LENGTH)
    print("BATCH_SIZE:", BATCH_SIZE)
    print("GRAD_ACCUM_STEPS:", GRAD_ACCUM_STEPS)
    print("Effective batch size:", BATCH_SIZE * GRAD_ACCUM_STEPS)
    print("EPOCHS:", EPOCHS)
    print("LR:", LR)
    print("Total update steps:", total_update_steps)

    best_macro_f1 = -1.0
    all_epoch_metrics = []

    for epoch in range(1, EPOCHS + 1):
        model.train()

        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")

        for step, batch in enumerate(progress, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}

            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                outputs = model(**batch)
                loss = outputs.loss / GRAD_ACCUM_STEPS

            scaler.scale(loss).backward()

            running_loss += loss.item() * GRAD_ACCUM_STEPS

            if step % GRAD_ACCUM_STEPS == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)

                scaler.step(optimizer)
                scaler.update()

                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step % 50 == 0:
                progress.set_postfix({
                    "loss": running_loss / step,
                    "lr": scheduler.get_last_lr()[0],
                })

        eval_result = evaluate(model, val_loader, val_df, f"epoch_{epoch}")
        metrics = eval_result["metrics"]
        all_epoch_metrics.append(metrics)

        save_eval_outputs(eval_result, f"epoch_{epoch}")

        if metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = metrics["macro_f1"]

            best_dir = OUT_DIR / "best_model"
            best_dir.mkdir(exist_ok=True)

            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)

            save_eval_outputs(eval_result, "best")

            print(f"[INFO] New best model saved. Macro-F1: {best_macro_f1:.4f}")

    pd.DataFrame(all_epoch_metrics).to_csv(
        OUT_DIR / "epoch_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n[INFO] Training finished.")
    print("[INFO] Best Macro-F1:", best_macro_f1)
    print("[INFO] Outputs saved to:", OUT_DIR)


if __name__ == "__main__":
    main()