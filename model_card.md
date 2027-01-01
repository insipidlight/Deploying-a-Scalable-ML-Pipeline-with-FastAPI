# Model Card
## Model Details
Histogram-based Gradient Boosting Classification Tree

The default setup uses Grid Search Cross-validation in `model.py`; alternatively using the best hyperparameters found during development:
- **max_features**: 0.5
- **min_samples_leaf**: 70
- **max_leaf_nodes**: 31
- **max_iter**: 100
- **learning_rate**: 0.1
- **l2_regularization**: 0.1
- **random_state**: 0

## Intended Use
This model is for educational use. It classifies the provided US Census dataset based on income categories of higher or lower than $50k (USD) of individual income, based on the given personal attributes. It is meant for project assignment purposes, and is not indended for any other decisions or usage outside of an educational context. The users are me and any Udacity evaluator who is running the model.

## Data
The dataset `data/census.csv` was provided by Udacity, containing US Census data. It has 32561 rows. This workflow split it into training and validation (evaluation) sets, with a ratio of 99:1.

### Training Set
The 99% portion was prepared using One Hot Encoding (for the categorical features listed below) with Label Binarizing (for `salary`). Then, during model refinement, it was fed into Grid Search cross-validation, with a Stratified K-Fold with a k of 10. These were presented as optional enhancements for this project. After finding reasonably good hyperparameters, I set these as defaults and added a new parameter to `train_model()' of `search_cv`; when set to True, this re-runs grid search, which (warning!) took quite a long time to run (20 minutes).

#### Categorical Features
- workclass
- education
- marital-status
- occupation
- relationship
- race
- sex
- native-country

### Evaluation Set
1% of the dataset produced by `train_test_split()` was kept for validation purposes. Because K-fold cross validation was used, this proportion is much smaller than it would be in a typical split. 

## Metrics
The model was evaluated using F1, precision, and recall scores:
| Metric     | Score  |
| ---------- | ------ |
| Precision: | 0.8415 |
| Recall:    | 0.7263 |
| F1:        | 0.7797 |

## Ethical Considerations
The data is anonymized; however, the classification here deals with sensitive and protected personal categories (race, sex, native country). This implies bias, and the model should NOT be used in any other context, apart from within my submission of this Udacity project.

## Caveats and Recommendations
The included data features primarily focus on personal characteristics. Additionally, the features are not granular enough to provide non-biased predictions based on actionable and non-personal information. This model is therefore not viable for real-world usage. I could not get Aequitas working to test, possibly due to version incompatibilities, but am very interested to see the output if I ever can get it working when I have time in the future.