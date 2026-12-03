import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, Dataset

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE_DIR)
os.makedirs("models", exist_ok=True)

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

print("Loading train and test datasets...")
train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

categorical_features = [
    "AIRLINE_CODE",
    "ORIGIN",
    "DEST",
    "DEP_HOUR",
    "DAY_OF_WEEK",
    "MONTH",
]
numeric_features = ["DISTANCE"]
target = "IS_DELAYED"

X_train_full = train_df[categorical_features + numeric_features]
y_train_full = train_df[target].values
X_test = test_df[categorical_features + numeric_features]
y_test = test_df[target].values

X_tr, X_val, y_tr, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.1,
    random_state=42,
    stratify=y_train_full,
)

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", StandardScaler(), numeric_features),
    ]
)

print("Fitting preprocessor...")
X_tr_enc = preprocessor.fit_transform(X_tr)
X_val_enc = preprocessor.transform(X_val)
X_test_enc = preprocessor.transform(X_test)


class SparseDataset(Dataset):
    def __init__(self, X_sparse, y):
        self.X = X_sparse
        self.y = y

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return idx


def make_collate_fn(X_sparse, y_arr):
    def collate_fn(indices):
        idx = np.array(indices)
        xb = torch.tensor(X_sparse[idx].toarray(), dtype=torch.float32)
        yb = torch.tensor(y_arr[idx], dtype=torch.float32).unsqueeze(1)
        return xb, yb

    return collate_fn


batch_size = 2048
train_loader = DataLoader(
    SparseDataset(X_tr_enc, y_tr),
    batch_size=batch_size,
    shuffle=True,
    collate_fn=make_collate_fn(X_tr_enc, y_tr),
)
val_loader = DataLoader(
    SparseDataset(X_val_enc, y_val),
    batch_size=batch_size,
    shuffle=False,
    collate_fn=make_collate_fn(X_val_enc, y_val),
)
test_loader = DataLoader(
    SparseDataset(X_test_enc, y_test),
    batch_size=batch_size,
    shuffle=False,
    collate_fn=make_collate_fn(X_test_enc, y_test),
)


class FlightDelayNN(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)


model = FlightDelayNN(X_tr_enc.shape[1]).to(device)
pos_weight = torch.tensor(
    [(y_tr == 0).sum() / (y_tr == 1).sum()], dtype=torch.float32, device=device
)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

best_val_loss = float("inf")
best_state = None
patience = 3
no_improve = 0
max_epochs = 20

print("Training PyTorch neural network...")
for epoch in range(1, max_epochs + 1):
    model.train()
    train_loss = 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * xb.size(0)
    train_loss /= len(y_tr)

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            val_loss += loss.item() * xb.size(0)
    val_loss /= len(y_val)

    print(f"Epoch {epoch:02d}/{max_epochs} - train_loss: {train_loss:.4f} - val_loss: {val_loss:.4f}")

    if val_loss < best_val_loss - 1e-4:
        best_val_loss = val_loss
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        no_improve = 0
    else:
        no_improve += 1
        if no_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch}.")
            break

if best_state is not None:
    model.load_state_dict(best_state)
    model.to(device)

print("\nEvaluating on test set...")
model.eval()
all_probs = []
with torch.no_grad():
    for xb, _ in test_loader:
        xb = xb.to(device)
        probs = torch.sigmoid(model(xb)).cpu().numpy().ravel()
        all_probs.append(probs)

y_prob = np.concatenate(all_probs)
y_pred = (y_prob >= 0.5).astype(int)

print(f"Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"Test ROC-AUC:  {roc_auc_score(y_test, y_prob):.4f}\n")
print(classification_report(y_test, y_pred, target_names=["On-Time", "Delayed"]))

joblib.dump(preprocessor, "models/nn_torch_preprocessor.joblib")
torch.save(model.state_dict(), "models/nn_torch_model.pt")
print("Saved preprocessor to models/nn_torch_preprocessor.joblib")
print("Saved PyTorch model to models/nn_torch_model.pt")
