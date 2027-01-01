import pandas as pd
import pytest
import requests
import warnings
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler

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
    """Generate test df."""

    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6, 7, 8, 9],
            "species": [
                "dog",
                "dog",
                "cat",
                "cat",
                "sparrow",
                "cow",
                "giraffe",
                "pig",
                "eel",
            ],
            "vibes": [
                "epic",
                "rad",
                "yolo",
                "rad",
                "awesome",
                "epic",
                "rad",
                "epic",
                "awesome",
            ],
            "elevation": [1.3, 0.7, 6.7, 0.2, 5.4, 1.5, 3.5, 2.4, -3.4],
            "in_air_or_water": [0, 0, 1, 0, 1, 0, 1, 0, 1],
        }
    )

    # create a boolean to test classification on
    df["awesome_and_epic"] = df["vibes"].isin(["awesome", "epic"]).astype(int)
    df = df.drop(columns=["vibes"])

    return df


@pytest.fixture
def cat_features():
    """Get list of categorical features."""
    return ["species"]


def test_1_process_data(test_data, cat_features):
    """Test ml.data.process_data() with a made up dataset."""
    train, test = train_test_split(
        test_data,
        test_size=0.20,
        random_state=0,
    )

    X_train, y_train, encoder, lb = process_data(
        X=train,
        categorical_features=cat_features,
        label="in_air_or_water",
        training=True,
    )

    assert X_train.shape[0] == 7, f"Expected 7 rows in X_train, got {X_train.shape[0]}"


def test_2_performance_on_categorical_slice(test_data, cat_features):
    """Test ml.model.performance_on_categorical_slice() with a made up dataset."""

    df = test_data.copy()
    df.drop(columns=["id"], inplace=True)

    df["abs_elevation"] = (
        MinMaxScaler()
        .fit_transform(abs(df["elevation"]).to_numpy().reshape(-1, 1))
        .ravel()
    )
    df.drop(columns=["elevation"])

    X, y, encoder, lb = process_data(
        X=df, categorical_features=cat_features, label="in_air_or_water", training=True
    )

    model = KNeighborsClassifier(n_neighbors=1).fit(X, y)

    metrics = performance_on_categorical_slice(
        df, "species", "cat", cat_features, "in_air_or_water", encoder, lb, model
    )

    expected_metrics = (1.0, 1.0, 1.0)
    assert metrics == expected_metrics, f"Expected {expected_metrics}, got {metrics}"


def test_3_api():
    """
    If the API interface endpoint is running,
    tests inference matches an expected result
    """

    r = None

    try:
        r = requests.get("http://127.0.0.1:8000", timeout=1000)

        print(r.status_code)
        print(r.json())

        data = {
            "age": 40,
            "workclass": "Local-gov",
            "fnlgt": 254874,
            "education": "Doctorate",
            "education-num": 16,
            "marital-status": "Married-civ-spouse",
            "occupation": "Prof-specialty",
            "relationship": "Wife",
            "race": "Other",
            "sex": "Female",
            "capital-gain": 8000,
            "capital-loss": 0,
            "hours-per-week": 40,
            "native-country": "United-States",
        }

        r = requests.post("http://127.0.0.1:8000/data", json=data, timeout=2000)

        print(r.status_code)
        response = r.json()
        print(response)
        assert (
            str(response) == "{'result': '>50K'}"
        ), f"Expected '>50K', got {str(response)}"

    except requests.exceptions.ConnectionError:
        pytest.skip("API is not running, start it to test")
