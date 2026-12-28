import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from preprocessing import NUMERIC



# Split the data so that all stays of a patient end up in the same set.
def split_by_patient(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train, test = next(splitter.split(data, groups=data["patient_nbr"]))
    return data.iloc[train], data.iloc[test]



# All categorical variables.
CATEGORICAL = [
    "race", "gender", "medical_specialty", "diag_1", "insulin", "A1Cresult",
    "max_glu_serum", "admission_type", "admission_source", "discharge_disposition"
]

# Encode categorical and scale numeric variables. Binary variables remain unchanged.
def build_preprocessor() -> ColumnTransformer:
    categorical = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    )
    return ColumnTransformer([
        ("categorical", categorical, CATEGORICAL),
        ("numeric", StandardScaler(), ["age", *NUMERIC]),
    ], remainder="passthrough", verbose_feature_names_out=False)


# Combine the preprocessing with each model.
def build_models() -> dict[str, Pipeline]:
    return {
        "Logistic regression": make_pipeline(
            build_preprocessor(),
            LogisticRegression(max_iter=1000)
        ),
        "Decision tree": make_pipeline(
            build_preprocessor(),
            DecisionTreeClassifier(max_depth=5, min_samples_leaf=100, random_state=42)
        ),
        "Gradient boosting": make_pipeline(
            build_preprocessor(),
            HistGradientBoostingClassifier(early_stopping=False, random_state=42)
        ),
    }



# Metrics used to compare the models.
METRICS = {
    "AUROC": "roc_auc",
    "AUPRC": "average_precision",
    "Brier score": "neg_brier_score"
}

# Compare the models with 5-fold cross-validation, keeping all stays of a patient in the same fold.
def cross_validate_models(models: dict[str, Pipeline], X: pd.DataFrame, y: pd.Series, groups: pd.Series) -> pd.DataFrame:
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    rows = {}
    for name, model in models.items():
        scores = cross_validate(model, X, y, groups=groups, cv=folds, scoring=METRICS)
        rows[name] = {}
        for metric in METRICS:
            values = abs(scores[f"test_{metric}"])
            rows[name][metric] = f"{values.mean():.3f} ± {values.std():.3f}"

    return pd.DataFrame.from_dict(rows, orient="index")


# Evaluate the predicted risks of a fitted model.
def evaluate(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> pd.Series:
    risk = model.predict_proba(X)[:, 1]
    return pd.Series({
        "AUROC": roc_auc_score(y, risk),
        "AUPRC": average_precision_score(y, risk),
        "Brier score": brier_score_loss(y, risk)
    }).round(3)



# Compute odds ratios, relative to the most frequent category of each categorical variable.
def odds_ratios(model: Pipeline, X: pd.DataFrame) -> pd.Series:
    coefficients = pd.Series(model[-1].coef_[0], index=model[:-1].get_feature_names_out())
    for column in CATEGORICAL:
        reference = f"{column}_{X[column].mode()[0]}"
        categories = coefficients.index.str.startswith(f"{column}_")
        coefficients[categories] -= coefficients[reference]
        coefficients = coefficients.drop(reference)

    return np.exp(coefficients).sort_values()