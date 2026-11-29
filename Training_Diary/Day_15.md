# Day 15 - XGBoost for Tabular Classification
## Learning goals

- Recognize XGBoost as a gradient-boosted tree library with a scikit-learn style interface.
- Understand common settings such as tree depth, boosting rounds, and learning rate.
- Train a binary classifier, review its metrics, and inspect a feature-importance chart.

## 1. What is XGBoost?

XGBoost is a library for gradient-boosted decision trees. It adds trees in sequence so later trees improve the current set of predictions. Its classifier follows a familiar pattern: create the model, call `fit`, and then use `predict`. The main difference is the extra library and its model settings.

If XGBoost is not installed in your notebook environment, install it with:

```text
pip install xgboost
```

Restart the notebook kernel if needed. Never paste API keys or private data into a shared notebook.

## 2. Important settings

| Setting | Meaning | Beginner starting point |
| --- | --- | --- |
| `n_estimators` | Number of boosting rounds (trees). | 100-200 |
| `learning_rate` | How much each new tree changes the model. | 0.03-0.1 |
| `max_depth` | Maximum depth of each tree. | 3-5 |
| `subsample` | Fraction of training rows used in a boosting round. | 0.8-1.0 |
| `colsample_bytree` | Fraction of columns available to each tree. | 0.8-1.0 |

These are starting points for learning, not guaranteed best values. The right settings depend on the data and should be selected using training data and cross-validation, then checked on a held-out test set.

## 3. Prepare and split the course dataset

The feature columns match the supplied Day 11-18 notebooks. If your copy of the dataset has different names, inspect `df.columns` and update the list before fitting.

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier

df = pd.read_csv("Teen_Mental_Health_Dataset.csv")

features = [
    "daily_social_media_hours",
    "sleep_hours",
    "academic_performance",
    "stress_level",
    "anxiety_level",
    "addiction_level",
]

X = df[features]
y = df["depression_label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

## 4. Train, predict, and evaluate

Use the same test split as the other model examples. This makes the comparison more meaningful. The classification report gives precision, recall, and F1 for each class as well as an overall summary.

```python
model = XGBClassifier(
    n_estimators=150,
    learning_rate=0.05,
    max_depth=3,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42,
)

model.fit(X_train, y_train)
prediction = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, prediction))
print(classification_report(y_test, prediction))
```

## 5. Inspect feature importance

A tree model can report which features it used most for its splits. This is a quick global summary of model behavior. It does not tell us that a feature causes the target, and it does not explain every individual prediction.

```python
import pandas as pd
import matplotlib.pyplot as plt

importance = pd.Series(model.feature_importances_, index=features)
importance = importance.sort_values()

importance.plot(kind="barh", color="teal")
plt.title("XGBoost Feature Importance")
plt.xlabel("Importance score")
plt.tight_layout()
plt.show()
```

## 6. Advantages and limitations

| Advantages | Limitations |
| --- | --- |
| Strong baseline for many tabular classification problems. | Needs extra installation and can take time to tune. |
| Can model non-linear patterns and feature interactions. | A high score does not guarantee good performance on new data. |
| Offers controls to limit overly complex trees. | Feature importance is not a causal explanation. |

## Common mistakes

- Forgetting to use the same feature columns in training and prediction.
- Tuning parameters repeatedly against the test set. Keep the test set for a final check.
- Treating the model output as a diagnosis. This classroom dataset is not a clinical tool.

## Practice

Train once with `max_depth=2` and once with `max_depth=5`. Compare class-wise F1 and the importance chart. Write down one reason why the model with the higher accuracy might still not be the better choice.

