# Day 17 – Feature Selection: Wrapper Methods

## Topics Covered

- Wrapper Method
- Forward Selection
- Backward Elimination
- Recursive Feature Elimination (RFE)
- Recursive Feature Elimination with Cross Validation (RFECV)
- Comparison of wrapper methods

## Practice Tasks and Code

A Wrapper Method is a feature selection technique in which a machine learning algorithm is used to evaluate different subsets of features and select the combination that gives the best model performance.

```python
from google.colab import drive
drive.mount('/content/drive')
```

```python
import pandas as pd

df = pd.read_csv("/content/drive/MyDrive/Teen_Mental_Health_Dataset.csv")
```

```python
from sklearn.preprocessing import LabelEncoder

X = df.drop("depression_label", axis=1)
y = df["depression_label"]

categorical = [
    "gender",
    "platform_usage",
    "social_interaction_level"
]

le = LabelEncoder()

for col in categorical:
    X[col] = le.fit_transform(X[col])
```

Forward Selection starts with zero features. It adds one feature at a time. After each addition, it checks whether the model accuracy improves. If yes, keep the feature. Otherwise, discard it.

No Features -> Age -> Age + Stress -> Age + Stress + Anxiety -> Age + Stress + Anxiety + Sleep -> Stop

```python
from sklearn.linear_model import LogisticRegression
from mlxtend.feature_selection import SequentialFeatureSelector

model = LogisticRegression(max_iter=1000)

forward = SequentialFeatureSelector(
    model,
    k_features=5,
    forward=True,
    floating=False,
    scoring="accuracy",
    cv=5
)

forward.fit(X, y)
```

```python
selected = list(forward.k_feature_names_)

print(selected)
print(forward.k_score_)
```

```python
from sklearn.tree import DecisionTreeClassifier
from mlxtend.feature_selection import SequentialFeatureSelector

model1 = DecisionTreeClassifier(random_state=42)

forward1 = SequentialFeatureSelector(
    model,
    k_features=5,
    forward=True,
    scoring='accuracy',
    cv=5
)

forward1.fit(X, y)

print(forward.k_feature_names_)
print("Accuracy:", forward.k_score_)
```

Backward Elimination starts with all features. Then removes one feature at a time. If removing a feature does not reduce performance, it is permanently removed.

All Features -> Remove Gender -> Remove Platform -> Remove Age -> Best Features Remain

```python
backward = SequentialFeatureSelector(

    model,

    k_features=5,

    forward=False,

    floating=False,

    scoring="accuracy",

    cv=5

)

backward.fit(X, y)
```

```python
print(backward.k_feature_names_)
print(backward.k_score_)
```

```python
print("Forward :", forward.k_feature_names_)

print("Backward :", backward.k_feature_names_)
```

This is probably the most popular wrapper method. It starts with all features. It trains the model. Ranks all features. Removes the least important feature. Repeats until the required number of features remain.

12 Features ->Train Model -> Remove Least Important -> 11 Features -> Train Again -> Remove Least Important -> Continue -> 5 Features

```python
from sklearn.feature_selection import RFE

model = LogisticRegression(max_iter=1000)

selector = RFE(

    estimator=model,

    n_features_to_select=5

)

selector.fit(X, y)
```

```python
selected = X.columns[selector.support_]

print(selected)
```

```python
ranking = pd.DataFrame({

    "Feature": X.columns,

    "Rank": selector.ranking_

})

print(ranking.sort_values("Rank"))
```

## RFECV (Recursive Feature Elimination with Cross Validation)

This is the smart version of RFE. Instead of asking How many features should I keep? RFECV automatically decides.

```python
from sklearn.feature_selection import RFECV

rfecv = RFECV(

    estimator=LogisticRegression(max_iter=1000),

    step=1,

    cv=5,

    scoring="accuracy"

)

rfecv.fit(X, y)
```

```python
print("Optimal Features")

print(rfecv.n_features_)
```

```python
selected = X.columns[rfecv.support_]

print(selected)
```

```python
result = pd.DataFrame({

    "Feature": X.columns,

    "Selected": rfecv.support_,

    "Ranking": rfecv.ranking_

})

print(result)
```

```python
print("Forward Selection")
print(list(forward.k_feature_names_))

print()

print("Backward Elimination")
print(list(backward.k_feature_names_))

print()

print("RFE")
print(list(X.columns[selector.support_]))

print()

print("RFECV")
print(list(X.columns[rfecv.support_]))
```

## Key Learnings

- The notebook covers wrapper Method.
- The notebook covers forward Selection.
- The notebook covers backward Elimination.
- The notebook covers recursive Feature Elimination (RFE).
- The notebook covers recursive Feature Elimination with Cross Validation (RFECV).
- The notebook covers comparison of wrapper methods.
