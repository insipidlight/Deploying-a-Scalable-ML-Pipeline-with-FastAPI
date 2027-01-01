import os
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

from ml.data import process_data
from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    performance_on_categorical_slice,
    save_model,
    train_model,
)

# Load CSV
project_path = Path(
    os.environ.get(
        "PROJECT_PATH",
        '~/Documents/WGU/d501_ML-devops/Deploying-a-Scalable-ML-Pipeline-with-FastAPI'
    )
).expanduser()
data_path = os.path.join(project_path, 'data', 'census.csv')
print(data_path)
data = pd.read_csv(data_path)

# Split the provided data into training and testing
# Optional enhancement: use K-fold cross validation instead of a train-test split.
train, test = train_test_split(
    data,
    test_size=0.01,
    random_state=0,
    # stratify=data["salary"],
)

# DO NOT MODIFY
cat_features = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]

# Use the process_data function provided to process the data.
# do not need to pass encoder and lb as input
X_train, y_train, encoder, lb = process_data(
    X=train,
    categorical_features=cat_features,
    label="salary",
    training=True
)

X_valid, y_valid, _, _ = process_data(
    X=test,
    categorical_features=cat_features,
    label="salary",
    training=False,
    encoder=encoder,
    lb=lb,
)

model = train_model(X_train, y_train, search_cv=False)

# save the model and the encoder
model_path = os.path.join(project_path, "model", "model.pkl")
save_model(model, model_path)
encoder_path = os.path.join(project_path, "model", "encoder.pkl")
save_model(encoder, encoder_path)

# load the model
model = load_model(model_path) 

preds = inference(model, X_valid)

# Calculate and print the metrics
p, r, fb = compute_model_metrics(y_valid, preds)
print(f"Precision: {p:.4f} | Recall: {r:.4f} | F1: {fb:.4f}")

# Compute the performance on model slices using the performance_on_categorical_slice function
# iterate through the categorical features
with open("slice_output.txt", "w", encoding="utf-8") as f:
    for col in cat_features:
        # iterate through the unique values in one categorical feature
        for slicevalue in sorted(test[col].unique()):
            count = test[test[col] == slicevalue].shape[0]
            p, r, fb = performance_on_categorical_slice(
                test, col, slicevalue, cat_features, "salary", encoder, lb, model
            )
            print(f"{col}: {slicevalue}, Count: {count:,}", file=f)
            print(f"Precision: {p:.4f} | Recall: {r:.4f} | F1: {fb:.4f}", file=f)