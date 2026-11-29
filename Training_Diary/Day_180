# Day 18 – Hyperparameter Tuning

## Topics Covered

- Parameters vs Hyperparameters
- Decision Tree hyperparameters
- Random Forest hyperparameters
- Train-test split and baseline model
- Grid Search CV
- Randomized Search CV

## Practice Tasks and Code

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

Hyperparameter tuning is the process of finding the best combination of model settings before training the model so that it achieves the highest performance.

Think of it as adjusting the settings of a machine before using it.

| Parameters                            | Hyperparameters                        |
| ------------------------------------- | -------------------------------------- |
| Learned automatically during training | Set before training                    |
| Model calculates them                 | User chooses them                      |
| Examples: Weights, Bias               | max_depth, n_estimators, learning_rate |
| Cannot be manually selected           | Can be manually changed                |

Decision Tree
| Hyperparameter    | Meaning                           |
| ----------------- | --------------------------------- |
| max_depth         | Maximum tree depth                |
| min_samples_split | Minimum samples required to split |
| min_samples_leaf  | Minimum samples in each leaf      |
| criterion         | Gini or Entropy                   |

Random Forest
| Hyperparameter   | Meaning                           |
| ---------------- | --------------------------------- |
| n_estimators     | Number of trees                   |
| max_depth        | Maximum depth                     |
| max_features     | Features considered at each split |
| min_samples_leaf | Minimum samples per leaf          |

KNN
| Hyperparameter | Meaning                     |
| -------------- | --------------------------- |
| n_neighbors    | Number of nearest neighbors |
| metric         | Distance metric             |
| weights        | Uniform or distance         |


SVM
| Hyperparameter | Meaning                           |
| -------------- | --------------------------------- |
| C              | Regularization strength           |
| kernel         | Linear, RBF, Polynomial           |
| gamma          | Influence of each training sample |

```python
from sklearn.model_selection import train_test_split

X_train,X_test,y_train,y_test=train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

model = DecisionTreeClassifier(random_state=42)

model.fit(X_train,y_train)

pred=model.predict(X_test)

print("Accuracy:",accuracy_score(y_test,pred))
```

```python
from sklearn.model_selection import GridSearchCV

params = {

    'max_depth':[2,4,6,8,10],

    'criterion':['gini','entropy'],

    'min_samples_split':[2,5,10]

}
```

```python
grid = GridSearchCV(

    DecisionTreeClassifier(random_state=42),

    param_grid=params,

    cv=5,

    scoring='accuracy'

)

grid.fit(X_train,y_train)
```

```python
print(grid.best_params_)
```

```python
print(grid.best_score_)
```

```python
from sklearn.model_selection import RandomizedSearchCV

from scipy.stats import randint

params = {

'max_depth':randint(2,15),

'min_samples_split':randint(2,10),

'criterion':['gini','entropy']

}

random = RandomizedSearchCV(

DecisionTreeClassifier(random_state=42),

param_distributions=params,

n_iter=15,

cv=5,

random_state=42

)

random.fit(X_train,y_train)

print(random.best_params_)
print(random.best_score_)
```

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

params = {

'n_estimators':[50,100,200],

'max_depth':[5,10,15],

'min_samples_split':[2,5],

'max_features':['sqrt','log2']

}
```

```python
grid = GridSearchCV(

RandomForestClassifier(random_state=42),

params,

cv=5,

scoring='accuracy'

)

grid.fit(X_train,y_train)
```

```python
print(grid.best_params_)
```

## Key Learnings

- The notebook covers parameters vs Hyperparameters.
- The notebook covers decision Tree hyperparameters.
- The notebook covers random Forest hyperparameters.
- The notebook covers train-test split and baseline model.
- The notebook covers grid Search CV.
- The notebook covers randomized Search CV.
