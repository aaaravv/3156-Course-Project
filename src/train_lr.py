import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE_DIR)
os.makedirs("models", exist_ok=True)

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

X_train = train_df[categorical_features + numeric_features]
y_train = train_df[target]
X_test = test_df[categorical_features + numeric_features]
y_test = test_df[target]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", StandardScaler(), numeric_features),
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ]
)

print("Training Logistic Regression...")
model.fit(X_train, y_train)

print("\nEvaluating on test set...")
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print(f"Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"Test ROC-AUC:  {roc_auc_score(y_test, y_prob):.4f}\n")
print(classification_report(y_test, y_pred, target_names=["On-Time", "Delayed"]))

joblib.dump(model, "models/lr_model.joblib")
print("Saved trained model to models/lr_model.joblib")
