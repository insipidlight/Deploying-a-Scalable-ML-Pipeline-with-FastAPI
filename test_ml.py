import os
import pandas as pd
import pytest
from aequitas import Audit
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


@pytest.fixture
def test_data():
    """ Generate Pandas test df."""
    sentient = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6, 7],
            "numeric_feat": [3.14, 2.72, 1.62, 4.20, 5.60, 4.89, 2.12],
            "species": ["dog", "dog", "cat", "cat", "sparrow", "cow", "giraffe"],
            "vibes": ["epic", "awesome", "rad", "yolo", "awesome", "epic", "rad"]
        }
    )
    return sentient


# @pytest.fixture
# def dataset():
#     """ Load the dataset. """
#     project_path = os.path.expanduser("~/Documents/WGU/d501_ML-devops/Deploying-a-Scalable-ML-Pipeline-with-FastAPI")
#     data_path = os.path.join(project_path, "data", "census.csv")
#     print(data_path)
#     data = pd.read_csv(data_path)
#     return data



def test_1_process_data(test_data):
    """ Test ml.data.process_data() with a made up dataset. """
    train, test = train_test_split(
        test_data,
        test_size=0.20,
        random_state=0,
    )

    cat_features = ["species"]

    X_train, y_train, encoder, lb = process_data(
        X=train,
        categorical_features=cat_features,
        label="vibes",
        training=True
    )

    assert X_train.shape[0] == 5, f"Expected 5 rows in X_train, got {X_train.shape[0]}"


# # TODO: implement the second test. Change the function name and input as needed
def test_two(test_data):
    """ Test ml.model.performance_on_categorical_slice() with a made up dataset. """
    X, y, encoder, lb = process_data(
        test_data, categorical_features=["species"], label="target", training=True
    )
    slice = performance_on_categorical_slice(
        test_data, "species", "dog", ["species"], "vibes", None, None, None
    )

    assert slice.shape[0] == 2, f"Expected 2 rows in slice, got {slice.shape[0]}"


# # TODO: implement the third test. Change the function name and input as needed
# def test_three():
#     """
#     # add description for the third test
#     """
#     for cat_feat in data["categorical_feat"].unique():
#         avg_value = data[data["categorical_feat"] == cat_feat]["numeric_feat"].mean()
#         assert (
#             2.5 > avg_value > 1.5
#         ), f"For {cat_feat}, average of {avg_value} not between 2.5 and 3.5."