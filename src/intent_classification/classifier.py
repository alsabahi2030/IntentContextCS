"""
Intent Classifier using CodeBERT
Classifies code comments into: what, why, how-to-use, how-it-is-done, property, others
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import RobertaTokenizer, RobertaModel
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import precision_recall_fscore_support, classification_report
from tqdm import tqdm


INTENT_LABELS = ["what", "why", "how-to-use", "how-it-is-done", "property", "others"]
LABEL2ID = {l: i for i, l in enumerate(INTENT_LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}


class IntentDataset(Dataset):
    """Dataset for <code, comment> pairs with intent labels."""

    def __init__(self, codes, comments, labels, tokenizer, max_length=512):
        self.codes = codes
        self.comments = comments
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.codes)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.codes[idx],
            self.comments[idx],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


class IntentClassifierModel(nn.Module):
    """CodeBERT-based intent classifier with 2-layer MLP head."""

    def __init__(self, model_name="microsoft/codebert-base", num_labels=6, dropout=0.1):
        super().__init__()
        self.encoder = RobertaModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_labels),
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]  # [CLS] token
        logits = self.classifier(cls_output)
        return logits


class IntentClassifier:
    """Train and use the intent classifier."""

    def __init__(self, model_name="microsoft/codebert-base", device=None):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = RobertaTokenizer.from_pretrained(model_name)
        self.model = None

    def train(self, codes, comments, labels, epochs=10, batch_size=32,
              lr=2e-5, num_folds=10, save_dir="models/intent_classifier"):
        """Train with k-fold cross-validation."""
        os.makedirs(save_dir, exist_ok=True)
        label_ids = [LABEL2ID[l] for l in labels]

        skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=42)
        fold_metrics = []

        for fold, (train_idx, val_idx) in enumerate(skf.split(codes, label_ids)):
            print(f"\n--- Fold {fold + 1}/{num_folds} ---")

            train_ds = IntentDataset(
                [codes[i] for i in train_idx],
                [comments[i] for i in train_idx],
                [label_ids[i] for i in train_idx],
                self.tokenizer,
            )
            val_ds = IntentDataset(
                [codes[i] for i in val_idx],
                [comments[i] for i in val_idx],
                [label_ids[i] for i in val_idx],
                self.tokenizer,
            )

            model = IntentClassifierModel(self.model_name).to(self.device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
            criterion = nn.CrossEntropyLoss()

            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=batch_size)

            best_f1 = 0
            for epoch in range(epochs):
                model.train()
                total_loss = 0
                for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False):
                    optimizer.zero_grad()
                    logits = model(
                        batch["input_ids"].to(self.device),
                        batch["attention_mask"].to(self.device),
                    )
                    loss = criterion(logits, batch["label"].to(self.device))
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()

                # Validation
                model.eval()
                all_preds, all_labels = [], []
                with torch.no_grad():
                    for batch in val_loader:
                        logits = model(
                            batch["input_ids"].to(self.device),
                            batch["attention_mask"].to(self.device),
                        )
                        preds = torch.argmax(logits, dim=-1).cpu().numpy()
                        all_preds.extend(preds)
                        all_labels.extend(batch["label"].numpy())

                p, r, f1, _ = precision_recall_fscore_support(
                    all_labels, all_preds, average="macro"
                )
                print(f"  Epoch {epoch+1}: loss={total_loss/len(train_loader):.4f}, "
                      f"P={p:.4f}, R={r:.4f}, F1={f1:.4f}")

                if f1 > best_f1:
                    best_f1 = f1
                    torch.save(model.state_dict(),
                              os.path.join(save_dir, f"best_fold{fold}.pt"))

            fold_metrics.append({"fold": fold, "precision": p, "recall": r, "f1": f1})

        # Report overall
        avg_p = np.mean([m["precision"] for m in fold_metrics])
        avg_r = np.mean([m["recall"] for m in fold_metrics])
        avg_f1 = np.mean([m["f1"] for m in fold_metrics])
        print(f"\n=== {num_folds}-Fold CV Results ===")
        print(f"  Macro-Precision: {avg_p:.4f}")
        print(f"  Macro-Recall:    {avg_r:.4f}")
        print(f"  Macro-F1:        {avg_f1:.4f}")

        with open(os.path.join(save_dir, "cv_results.json"), "w") as f:
            json.dump({"folds": fold_metrics, "avg_p": avg_p, "avg_r": avg_r, "avg_f1": avg_f1}, f, indent=2)

        return fold_metrics

    def load(self, model_path: str):
        """Load a trained model."""
        self.model = IntentClassifierModel(self.model_name).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

    def predict(self, code: str, comment: str) -> str:
        """Predict the intent of a single <code, comment> pair."""
        encoding = self.tokenizer(
            code, comment, truncation=True, max_length=512,
            padding="max_length", return_tensors="pt"
        )
        with torch.no_grad():
            logits = self.model(
                encoding["input_ids"].to(self.device),
                encoding["attention_mask"].to(self.device),
            )
        pred = torch.argmax(logits, dim=-1).item()
        return ID2LABEL[pred]

    def predict_batch(self, codes, comments, batch_size=32):
        """Predict intents for a batch of pairs."""
        results = []
        for i in range(0, len(codes), batch_size):
            batch_codes = codes[i:i+batch_size]
            batch_comments = comments[i:i+batch_size]
            for c, cm in zip(batch_codes, batch_comments):
                results.append(self.predict(c, cm))
        return results
