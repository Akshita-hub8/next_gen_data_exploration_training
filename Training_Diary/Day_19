# Day 19 - Cross-Validation and Reliable Model Evaluation
## Learning goals

- Explain why one train/test split can give a variable estimate of model performance.
- Use stratified K-fold cross-validation for a classification model.
- Choose metrics that reveal performance on both classes, especially if the target is imbalanced.

## 1. Holdout testing and cross-validation

A train/test split keeps some examples aside. The model learns from the training part, then is checked on the test part. This is easy to understand, but a result can change depending on which rows landed in the test set.

In K-fold cross-validation, the training data is divided into several parts called **folds**. The model is trained several times. Each time, one fold is used for validation and the other folds are used for training. The scores are summarized across folds.

> **Important separation:** Use cross-validation on the training data to compare or tune models. Keep the test set out of that process, then use it once for a final estimate. Looking at test results repeatedly can quietly turn the test set into training feedback.

## 2. Why use stratified folds?

Stratified K-fold tries to keep the class proportions similar in each fold. This is useful for binary classification, especially when one class has fewer examples. It does not fix an imbalanced dataset; it helps make the comparison less uneven.

| Metric | Question it answers | When it helps |
| --- | --- | --- |
| Accuracy | What fraction of predictions were correct? | Classes are reasonably balanced. |
| Precision | Of predicted positives, how many were correct? | False positives are costly. |
| Recall | Of actual positives, how many were found? | Missing positives is costly. |
| F1 | How well are precision and recall balanced? | A single positive-class score is useful. |

## 3. Cross-validate a baseline classifier

This example uses Random Forest because it is already present in the available Day 12 notebook. `cross_val_score` returns one score per fold. The mean describes the average; the standard deviation gives a rough sense of how much the fold scores vary.

```python
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    StratifiedKFold, cross_val_score, train_test_split
)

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

folds = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)
model = RandomForestClassifier(
    n_estimators=100, random_state=42
)

scores = cross_val_score(
    model, X_train, y_train, cv=folds, scoring="f1"
)
print("F1 scores by fold:", scores)
print("Mean F1:", scores.mean())
print("Score spread:", scores.std())
```

## 4. Keep a final test set

The previous cell creates the held-out test split before cross-validation, then scores folds using only the training portion. Now fit the chosen settings on that full training portion and report the held-out test metrics once.

```python
from sklearn.metrics import classification_report, confusion_matrix

final_model = RandomForestClassifier(
    n_estimators=100, random_state=42
)
final_model.fit(X_train, y_train)
test_prediction = final_model.predict(X_test)

print(confusion_matrix(y_test, test_prediction))
print(classification_report(y_test, test_prediction))
```

## Common mistakes

- Using the test set to choose the best parameters, then reporting it as an untouched test.
- Reporting only accuracy when one target class is rare.
- Ignoring the score spread. Two models with a similar mean can behave differently across folds.
- Preprocessing the full dataset before splitting. Fit learned preprocessing steps on training data only.

## Practice

Change the scoring value from `f1` to `accuracy` and compare the fold scores. Which metric better answers your question? Inspect the target class counts before choosing.

> **Uncertainty:** Cross-validation is a useful continuation of Day 18's search methods, but the available notebooks do not confirm that it was taught as a separate Day 19 topic.

