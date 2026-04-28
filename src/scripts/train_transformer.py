import os
import torch
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MAX_LEN = 128
BATCH_SIZE = 32
EPOCHS = 3
LR = 2e-5


class PawsDataset(Dataset):

    def __init__(self, s1, s2, labels, tokenizer):
        self.labels = labels

        self.encodings = tokenizer(
            s1,
            s2,
            truncation=True,
            padding=True,
            max_length=MAX_LEN
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def evaluate(model, loader, device):
    model.eval()

    preds, labels = [], []

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits

            preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            labels.extend(batch["labels"].cpu().numpy())

    return f1_score(labels, preds)


def main():

    print("\n🚀 TRAINING TRANSFORMER\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = load_dataset("paws", "labeled_final")

    train_df = dataset["train"].to_pandas()
    val_df = dataset["validation"].to_pandas()

    # drift labels
    y_train = (train_df["label"] == 0).astype(int).tolist()
    y_val = (val_df["label"] == 0).astype(int).tolist()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_ds = PawsDataset(
        train_df["sentence1"].tolist(),
        train_df["sentence2"].tolist(),
        y_train,
        tokenizer
    )

    val_ds = PawsDataset(
        val_df["sentence1"].tolist(),
        val_df["sentence2"].tolist(),
        y_val,
        tokenizer
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    best_f1 = 0
    os.makedirs("models", exist_ok=True)

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}")

        model.train()

        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}

            loss = model(**batch).loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        f1 = evaluate(model, val_loader, device)
        print("F1:", f1)

        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), "models/transformer_model.pt")
            print("✅ Saved best transformer")

    print("\n✅ Transformer training complete")


if __name__ == "__main__":
    main()