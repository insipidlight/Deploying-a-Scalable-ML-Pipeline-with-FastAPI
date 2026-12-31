import pickle
import numpy as np
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV, StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import fbeta_score, precision_score, recall_score
from ml.data import process_data


def train_model(X_train, y_train, search_cv=False):
    """
    Trains a machine learning model and returns it.

    Inputs
    ------
    X_train : np.array
        Training data.
    y_train : np.array
        Labels.
    search_cv : boolean
        If to run a CV search or not (intensive)
    Returns
    -------
    model
        Trained machine learning model.
    """

    if search_cv:
        param_grid = {
            # "loss":["deviance"],
            # "learning_rate": [0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2],
            # "min_samples_split": np.linspace(0.1, 0.5, 12),
            "min_samples_leaf": range(60, 80, 5),
            "max_leaf_nodes": [27, 30, 35, 42],
            # "max_depth": [5, 8],
            # "max_features": [0.3, 0.5, 0.7, 1.0],
            "max_iter": [100, 105, 110],
            # "max_bins": [200, 210, 220],
            "l2_regularization": [0.0, 0.1, 1.0],
            # "learning_rate": [0.13, 0.15, 0.17],
        }

        model = HistGradientBoostingClassifier(
            learning_rate=0.15,
            # max_features=0.5,
            random_state=0
        )

        # search = RandomizedSearchCV(
        #     estimator=model,
        #     param_distributions=param_grid,
        #     n_iter=4,
        #     cv=10,
        #     scoring='f1',  # e.g. "accuracy", "roc_auc"
        #     n_jobs=-1,
        #     # random_state=0,
        #     refit=True,
        #     verbose=3,
        # ).fit(X_train, y_train)

        search = GridSearchCV(
                model,
                n_jobs=-1,
                param_grid=param_grid,
                # verbose=3,
                scoring='f1',
                cv=StratifiedKFold(n_splits=10),
                # return_train_score=True
            ).fit(X_train, y_train)

        print(f"Best CV f1: {search.best_score_:.3f}")
        print(f"Best parameters: {search.best_params_}")

        return search.best_estimator_
    else:
        model = HistGradientBoostingClassifier(
            max_features=0.5,
            min_samples_leaf=70,
            max_leaf_nodes=31,
            max_iter=100,
            learning_rate=0.1,
            l2_regularization=0.1,
            random_state=0,
        ).fit(X_train, y_train)
        return model


def compute_model_metrics(y, preds):
    """
    Validates the trained machine learning model using precision, recall, and F1.

    Inputs
    ------
    y : np.array
        Known labels, binarized.
    preds : np.array
        Predicted labels, binarized.
    Returns
    -------
    precision : float
    recall : float
    fbeta : float
    """
    fbeta = fbeta_score(y, preds, beta=1, zero_division=1)
    precision = precision_score(y, preds, zero_division=1)
    recall = recall_score(y, preds, zero_division=1)
    return precision, recall, fbeta


def inference(model, X):
    """ Run model inferences and return the predictions.

    Inputs
    ------
    model : ???
        Trained machine learning model.
    X : np.array
        Data used for prediction.
    Returns
    -------
    preds : np.array
        Predictions from the model.
    """
    return model.predict(X)


def save_model(model, path):
    """ Serializes model to a file.

    Inputs
    ------
    model
        Trained machine learning model or OneHotEncoder.
    path : str
        Path to save pickle file.
    """
    with open(str(path), 'wb') as f:
        pickle.dump(model, f)


def load_model(path):
    """ Loads pickle file from `path` and returns it."""
    with open(path, 'rb') as f:
        return pickle.load(f)


def performance_on_categorical_slice(
    data, column_name, slice_value, categorical_features, label, encoder, lb, model
):
    """ Computes the model metrics on a slice of the data specified by a column name and
    Processes the data using one hot encoding for the categorical features and a
    label binarizer for the labels. This can be used in either training or
    inference/validation.

    Inputs
    ------
    data : pd.DataFrame
        Dataframe containing the features and label. Columns in `categorical_features`
    column_name : str
        Column containing the sliced feature.
    slice_value : str, int, float
        Value of the slice feature.
    categorical_features: list
        List containing the names of the categorical features (default=[])
    label : str
        Name of the label column in `X`. If None, then an empty array will be returned
        for y (default=None)
    encoder : sklearn.preprocessing._encoders.OneHotEncoder
        Trained sklearn OneHotEncoder, only used if training=False.
    lb : sklearn.preprocessing._label.LabelBinarizer
        Trained sklearn LabelBinarizer, only used if training=False.
    model : ???
        Model used for the task.

    Returns
    -------
    precision : float
    recall : float
    fbeta : float

    """
    df_temp = data[data[column_name] == slice_value]

    X_slice, y_slice, _, _ = process_data(
        X=df_temp,
        categorical_features=categorical_features,
        label=label,
        training=False if (encoder and lb) else True,
        encoder=encoder,
        lb=lb,
    )
    preds = model.predict(X_slice)
    precision, recall, fbeta = compute_model_metrics(y_slice, preds)
    return precision, recall, fbeta