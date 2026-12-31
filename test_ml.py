import pandas as pd
import pytest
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
    """ Generate test df. """

    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6, 7, 8, 9],
            "species": ["dog", "dog", "cat", "cat", "sparrow", "cow", "giraffe", "pig", "eel"],
            "vibes": ["epic", "rad", "yolo", "rad", "awesome", "epic", "rad", "epic", "awesome"],
            "elevation": [1.3, 0.7, 6.7, 0.2, 5.4, 1.5, 3.5, 2.4, -3.4],
            "in_air_or_water": [0, 0, 1, 0, 1, 0, 1, 0, 1],
        }
    )

    # create a boolean to test classification on
    df['awesome_and_epic'] = df['vibes'].isin(['awesome', 'epic']).astype(int)
    df = df.drop(columns=['vibes'])

    return df

@pytest.fixture
def cat_features():
    """ Get list of categorical features. """
    return ['species']


# @pytest.fixture
# def dataset():
#     """ Load the dataset. """
#     project_path = os.path.expanduser("~/Documents/WGU/d501_ML-devops/Deploying-a-Scalable-ML-Pipeline-with-FastAPI")
#     data_path = os.path.join(project_path, "data", "census.csv")
#     print(data_path)
#     data = pd.read_csv(data_path)
#     return data



def test_1_process_data(test_data, cat_features):
    """ Test ml.data.process_data() with a made up dataset. """
    train, test = train_test_split(
        test_data,
        test_size=0.20,
        random_state=0,
    )

    X_train, y_train, encoder, lb = process_data(
        X=train,
        categorical_features=cat_features,
        label='in_air_or_water',
        training=True
    )

    assert X_train.shape[0] == 7, f"Expected 7 rows in X_train, got {X_train.shape[0]}"


def test_2_performance_on_categorical_slice(test_data, cat_features):
    """ Test ml.model.performance_on_categorical_slice() with a made up dataset. """

    df = test_data.copy()
    df.drop(columns=['id'], inplace=True)

    df['abs_elevation'] = MinMaxScaler().fit_transform(
        abs(df['elevation']).to_numpy().reshape(-1, 1)
    ).ravel()
    df.drop(columns=['elevation'])

    X, y, encoder, lb = process_data(
        X=df,
        categorical_features=cat_features,
        label='in_air_or_water',
        training=True
    )

    model = KNeighborsClassifier(n_neighbors=1).fit(X, y)

    metrics = performance_on_categorical_slice(
        df, 'species', 'cat', cat_features, 'in_air_or_water', encoder, lb, model
    )
    print(f"DEBUG: test data metrics: {metrics}")

    assert len(metrics) == 3, f"Expected 3 metrics, got {(metrics)}"


# def test_three():
#     """
#     # add description for the third test
#     """
#     for cat_feat in data["categorical_feat"].unique():
#         avg_value = data[data["categorical_feat"] == cat_feat]["numeric_feat"].mean()
#         assert (
#             2.5 > avg_value > 1.5
#         ), f"For {cat_feat}, average of {avg_value} not between 2.5 and 3.5."