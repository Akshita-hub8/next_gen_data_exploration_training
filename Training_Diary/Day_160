# Day 16 – Feature Selection: Filter Methods

## Topics Covered

- Feature Selection and its benefits
- Types of feature selection
- Variance Thresholding
- Correlation Coefficient
- Chi-Squared Test
- Mutual Information
- F-Test (ANOVA)
- Comparison and ranking of selected features

## Practice Tasks and Code

Feature Selection is the process of selecting only the most important features (columns) from a dataset while removing irrelevant, redundant, or less useful features before training a machine learning model.

Problem without feature selection

50 Features -> Model -> Slow Training -> Overfitting -> Lower Accuracy

After Feature Selection

50 Features-> 10 Important Features-> Fast Training -> Better Accuracy -> Easy Interpretation

## Benefits

Faster model training

Better accuracy

Less overfitting

Easier interpretation

Less memory usage

Removes irrelevant columns

Types of feature selection:
1. Filter Method
2. Wrapper Method
3. Embedded Method

## Variance Thresholding

Variance Threshold removes features with very low variance, as they contribute little useful information to the learning process. Features with almost constant values are typically discarded.

```python
from google.colab import drive
drive.mount('/content/drive')
```

```python
import pandas as pd

df = pd.read_csv("/content/drive/MyDrive/Teen_Mental_Health_Dataset.csv")

df.head()
```

```python
X = df.drop("depression_label", axis=1)
y = df["depression_label"]

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

categorical_columns = [
    "gender",
    "platform_usage",
    "social_interaction_level"
]

for col in categorical_columns:
    X[col] = le.fit_transform(X[col])

print(X.head())
```

```python
from sklearn.feature_selection import VarianceThreshold

selector = VarianceThreshold(threshold=0.01)

X_var = selector.fit_transform(X)

selected_features = X.columns[selector.get_support()]

print("Selected Features after Variance Threshold:\n")
print(selected_features)
```

```python
variance = X.var()

variance_df = pd.DataFrame({
    "Feature": variance.index,
    "Variance": variance.values
})

variance_df = variance_df.sort_values(by="Variance", ascending=False)

print(variance_df)
```

```python
import matplotlib.pyplot as plt

variance_df.plot(
    x="Feature",
    y="Variance",
    kind="bar",
    figsize=(10,5)
)

plt.title("Variance of Each Feature")
plt.xlabel("Features")
plt.ylabel("Variance")

plt.xticks(rotation=45)

plt.show()
```

```python
from sklearn.feature_selection import VarianceThreshold

selector = VarianceThreshold(threshold=0.5)

X_new = selector.fit_transform(X)

selected_features = X.columns[selector.get_support()]

removed_features = X.columns[~selector.get_support()]
```

```python
print("Original Features")
print("-----------------")
print(list(X.columns))

print()

print("Selected Features")
print("-----------------")
print(list(selected_features))

print()

print("Removed Features")
print("----------------")
print(list(removed_features))
```

```python
variance_values = X.var()

result = pd.DataFrame({
    "Feature": X.columns,
    "Variance": variance_values,
    "Selected": selector.get_support()
})

print(result)
```

## Correlation Coefficient

The Correlation Coefficient measures the strength and direction of the relationship between a feature and the target variable. Features with higher absolute correlation values are generally considered more relevant.

```python
corr = df.corr(numeric_only=True)

target_corr = corr["depression_label"].drop("depression_label")

print(target_corr.sort_values(ascending=False))
```

```python
import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(8,6))

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.show()
```

## Chi Squared Test

The Chi-Square test evaluates the dependency between categorical features and the target variable. Features with higher Chi-Square scores are considered more important.

Higher values indicate a stronger relationship between the feature and the target variable.
Commonly used for classification tasks involving categorical data.

```python
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import chi2

scaler = MinMaxScaler()

X_scaled = scaler.fit_transform(X)

chi_selector = SelectKBest(score_func=chi2, k="all")

chi_selector.fit(X_scaled, y)

chi_scores = pd.DataFrame({
    "Feature": X.columns,
    "Chi2 Score": chi_selector.scores_
})

chi_scores = chi_scores.sort_values(
    by="Chi2 Score",
    ascending=False
)

print(chi_scores)
```

## Mutual Information

Mutual Information measures how much information a feature provides about the target variable. It can capture both linear and non-linear relationships.

Higher values indicate that the feature contains more useful information about the target.
A value of 0 indicates independence between the feature and target.

```python
from sklearn.feature_selection import mutual_info_classif

mi = mutual_info_classif(
    X,
    y,
    random_state=42
)

mi_scores = pd.DataFrame({
    "Feature": X.columns,
    "Mutual Information": mi
})

mi_scores = mi_scores.sort_values(
    by="Mutual Information",
    ascending=False
)

print(mi_scores)
```

```python
mi_scores.plot.bar(
    x="Feature",
    y="Mutual Information",
    figsize=(8,5)
)

plt.title("Mutual Information Scores")

plt.show()
```

## F-Test (ANOVA)

ANOVA (Analysis of Variance) measures whether the mean values of a feature differ significantly across target classes. Features with higher F-scores are generally more discriminative.

Higher F-scores indicate greater separation between classes.
Commonly used for classification problems with numerical features.

```python
from sklearn.feature_selection import f_classif

f_scores, p_values = f_classif(X, y)

anova = pd.DataFrame({
    "Feature": X.columns,
    "F Score": f_scores,
    "P Value": p_values
})

anova = anova.sort_values(
    by="F Score",
    ascending=False
)

print(anova)
```

```python
from sklearn.preprocessing import LabelEncoder

X = df.drop("depression_label", axis=1)
y = df["depression_label"]

le = LabelEncoder()

categorical_columns = [
    "gender",
    "platform_usage",
    "social_interaction_level"
]

for col in categorical_columns:
    X[col] = le.fit_transform(X[col])
temp = X.copy()

temp["depression_label"] = y
corr = temp.corr()

target_corr = corr["depression_label"].drop("depression_label")

print(target_corr)
print(len(target_corr))
```

```python
comparison = pd.DataFrame({
    "Feature": X.columns,
    "Correlation": target_corr.values,
    "Chi2": chi_selector.scores_,
    "Mutual_Info": mi,
    "F_Score": f_scores
})

comparison = comparison.sort_values(
    by="Mutual_Info",
    ascending=False
)

print(comparison)
```

```python
comparison["Correlation_Rank"] = comparison["Correlation"].abs().rank(ascending=False)
comparison["Chi2_Rank"] = comparison["Chi2"].rank(ascending=False)
comparison["MI_Rank"] = comparison["Mutual_Info"].rank(ascending=False)
comparison["F_Rank"] = comparison["F_Score"].rank(ascending=False)

print(comparison)
```

## Key Learnings

- The notebook covers feature Selection and its benefits.
- The notebook covers types of feature selection.
- The notebook covers variance Thresholding.
- The notebook covers correlation Coefficient.
- The notebook covers chi-Squared Test.
- The notebook covers mutual Information.
- The notebook covers f-Test (ANOVA).
- The notebook covers comparison and ranking of selected features.
