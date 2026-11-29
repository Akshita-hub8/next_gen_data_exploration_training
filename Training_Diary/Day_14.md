# Day 14 - Ensemble Learning: AdaBoost and Gradient Boosting
## Learning goals

- Explain what an ensemble is and how combining models can improve predictions.
- Describe the difference between bagging and boosting.
- Train AdaBoost and Gradient Boosting classifiers and compare their test results.

## 1. What is ensemble learning?

An ensemble combines predictions from several models. Instead of trusting one decision tree, it combines a group of trees. The models are combined because different trees can make different mistakes.

Random Forest, introduced in the available Day 12 notebook, is a **bagging** method: many trees are trained on varied samples and their results are combined. **Boosting** builds models in sequence. Later models focus more on examples that earlier models handled poorly.

| Method | How models are built | Simple picture |
| --- | --- | --- |
| Bagging | Many models are trained independently on varied data samples. | A group votes. |
| AdaBoost | A sequence of weak learners gives more attention to prior errors. | Correct missed cases. |
| Gradient Boosting | Each new tree learns a step that reduces the current loss. | Improve the answer step by step. |

## 2. Boosting in everyday language

Imagine a first quiz attempt misses several questions. A tutor reviews the missed questions, then prepares a second practice set that gives those topics more attention. A boosting model follows a related pattern: it adds small learners in sequence, with later learners correcting some errors from earlier ones.

> **Key idea:** A boosting model is not a collection of completely independent trees. The order matters because later trees are added to improve the current model.

## 3. Prepare the course dataset

The available notebooks use these six numeric columns to predict the binary `depression_label` column. Keep the same feature order when making predictions. This dataset is for classroom practice, not clinical assessment.

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier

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

If your dataset has different column names, check `df.columns` and update `features` before fitting.

## 4. Train and compare two boosting models

Start with modest settings. `n_estimators` is the number of boosting steps. `learning_rate` controls how strongly each step contributes. A smaller learning rate often needs more estimators.

```python
models = {
    "AdaBoost": AdaBoostClassifier(
        n_estimators=100, learning_rate=0.5, random_state=42
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=2,
        random_state=42,
    ),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    print("\n", name)
    print("Accuracy:", accuracy_score(y_test, prediction))
    print(classification_report(y_test, prediction))
```

### How to read the output

- **Accuracy** is the share of correct predictions.
- **Precision** asks how often a predicted positive is correct.
- **Recall** asks how many actual positives were found.
- **F1** combines precision and recall.

If the classes are imbalanced, do not choose a model from accuracy alone. The printed values depend on the dataset and split; no score is promised here.

## 5. Advantages and limitations

| Possible advantages | Things to watch |
| --- | --- |
| Can capture useful interactions between features. | Can overfit when trees are too deep or too numerous. |
| Often performs well on structured, tabular data. | Training is sequential, so it can be slower than parallel methods. |
| Offers settings for controlling model complexity. | Results depend on the split, class balance, and parameter choices. |

## Common mistakes

- Comparing models on different train/test splits. Keep the split fixed for a fair comparison.
- Increasing every parameter at once. Change one setting at a time and record the result.
- Calling feature importance a cause. Importance describes model use, not real-world causation.

## Practice

Change `n_estimators` to 50 and 150. Record precision, recall, and F1 for both models. Which metric changed most? Explain why a higher accuracy alone may not settle the choice.




