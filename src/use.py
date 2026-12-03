import os
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE_DIR)

raw = input("Enter flight details (AIRLINE,ORIGIN,DEST,DEP_HOUR,DAY_OF_WEEK,MONTH,DISTANCE): ").strip()
parts = [p.strip() for p in raw.split(",")]
if len(parts) != 7:
    raise ValueError("Expected 7 comma-separated values, e.g.: WN,DAL,MSY,20,1,12,436")

airline_code = parts[0].upper()
origin = parts[1].upper()
dest = parts[2].upper()
dep_hour = int(parts[3])
day_of_week = int(parts[4])
month = int(parts[5])
distance = float(parts[6])

input_df = pd.DataFrame(
    [
        {
            "AIRLINE_CODE": airline_code,
            "ORIGIN": origin,
            "DEST": dest,
            "DEP_HOUR": dep_hour,
            "DAY_OF_WEEK": day_of_week,
            "MONTH": month,
            "DISTANCE": distance,
        }
    ]
)


def predict_sklearn(model_path):
    model = joblib.load(model_path)
    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0, 1]
    return pred, prob


def predict_torch(prefix, is_nn):
    import torch
    import torch.nn as nn

    prep_path = f"models/{prefix}_preprocessor.joblib"
    weights_path = f"models/{prefix}_model.pt"
    preprocessor = joblib.load(prep_path)
    X_enc = preprocessor.transform(input_df).toarray()
    in_features = X_enc.shape[1]

    if is_nn:
        class FlightDelayNN(nn.Module):
            def __init__(self, n_in):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(n_in, 64),
                    nn.ReLU(),
                    nn.Linear(64, 32),
                    nn.ReLU(),
                    nn.Linear(32, 1),
                )

            def forward(self, x):
                return self.net(x)

        model = FlightDelayNN(in_features)
    else:
        class FlightDelayLR(nn.Module):
            def __init__(self, n_in):
                super().__init__()
                self.linear = nn.Linear(n_in, 1)

            def forward(self, x):
                return self.linear(x)

        model = FlightDelayLR(in_features)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()

    with torch.no_grad():
        xb = torch.tensor(X_enc, dtype=torch.float32, device=device)
        prob = torch.sigmoid(model(xb)).item()
    pred = int(prob >= 0.5)
    return pred, prob


def print_result(name, pred, prob):
    label = "Delayed (> 15 min)" if pred == 1 else "On-Time (<= 15 min)"
    print(f"\n[{name}]")
    print(f"  Prediction:        {label}")
    print(f"  Delay Probability: {prob * 100:.2f}%")


# 1. Neural Network (scikit-learn)
if os.path.exists("models/nn_model.joblib"):
    pred, prob = predict_sklearn("models/nn_model.joblib")
    print_result("Neural Network (scikit-learn)", pred, prob)
else:
    print("\n[Neural Network (scikit-learn)] Not trained yet.")

# 2. Logistic Regression (scikit-learn)
if os.path.exists("models/lr_model.joblib"):
    pred, prob = predict_sklearn("models/lr_model.joblib")
    print_result("Logistic Regression (scikit-learn)", pred, prob)
else:
    print("\n[Logistic Regression (scikit-learn)] Not trained yet.")

# 3. Neural Network (PyTorch)
if os.path.exists("models/nn_torch_model.pt") and os.path.exists("models/nn_torch_preprocessor.joblib"):
    pred, prob = predict_torch("nn_torch", is_nn=True)
    print_result("Neural Network (PyTorch)", pred, prob)
else:
    print("\n[Neural Network (PyTorch)] Not trained yet.")

# 4. Logistic Regression (PyTorch)
if os.path.exists("models/lr_torch_model.pt") and os.path.exists("models/lr_torch_preprocessor.joblib"):
    pred, prob = predict_torch("lr_torch", is_nn=False)
    print_result("Logistic Regression (PyTorch)", pred, prob)
else:
    print("\n[Logistic Regression (PyTorch)] Not trained yet.")
