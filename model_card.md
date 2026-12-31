# Model Card
## Model Details
- Type: Histogram-based Gradient Boosting Classification Tree

The default setup uses Grid Search Cross-validation in `model.py`; alternatively using the best hyperparameters found during development:

`{'max_iter': 100, 'max_leaf_nodes': 30}`

## Intended Use
This model is for educational use. It classifies the provided US Census dataset based on income categories of higher or lower than $50k (USD) of individual income, based on the given personal attributes. It is meant for project assignment purposes, and is not indended for any other decisions or usage outside of an educational context. The users are me and any Udacity evaluator who is running the model.

## Data
The dataset `data/census.csv` was provided by Udacity, containing US Census data. It has 32561 rows. It was split into 80/20 testing and training sets, with stratification based upon `salary`.

One Hot Encoding (for categorical features) with Label Binarizing was used for training preparation. K-Fold cross validation was used to train the models.

## Metrics
The model was evaluated using F1, precision, and recall scores:

Precision: 0.7695 | Recall: 0.6537 | F1: 0.7069

## Ethical Considerations
The data is anonymized; however, the classification here deals with sensitive and protected personal categories (race, sex, native country). This implies bias, and the model should NOT be used in any other context, apart from within my submission of this Udacity project.

## Caveats and Recommendations
The included data features primarily focus on personal characteristics. Additionally, the features are not granular enough to provide non-biased predictions based on actionable and non-personal information. This model is therefore not viable for real-world usage.

I could not get Aequitas working to test, possibly due to version incompatibilities? I think it would definitely be necessary to test this model in that way.