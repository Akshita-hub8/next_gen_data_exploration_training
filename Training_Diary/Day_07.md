# Day 07 – Handling Imbalanced Data

## Topics Covered

- Class imbalance and its effect on model learning
- Inspecting Placement_Status distribution
- Encoding target and categorical variables
- Stratified train-test split
- Random oversampling and random undersampling
- SMOTE, Tomek Links, ADASYN, and SMOTE-Tomek

## Practice Tasks and Code

Imbalanced data occurs when one class has much more data than another. Models may become biased toward the majority class, and accuracy can be misleading.

### Connecting Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

### Loading cleaned student dataset

```python
import pandas as pd

df = pd.read_csv("/content/drive/MyDrive/student_cleaned.csv")
```

### Previewing data

```python
df.head()
```

### Checking class counts

```python
df["Placement_Status"] = df["Placement_Status"].str.title()
df["Placement_Status"].value_counts()
```

### Visualizing class distribution

```python
import matplotlib.pyplot as plt
import seaborn as sns
sns.countplot(
    data=df,
    x="Placement_Status"
)

plt.show()
```

### Encoding and splitting the data

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Encode the target
le = LabelEncoder()
df["Placement_Status"] = le.fit_transform(df["Placement_Status"])

# One-hot encode categorical features
df = pd.get_dummies(df, drop_first=True)

X = df.drop("Placement_Status", axis=1)
y = df["Placement_Status"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
```

### Checking original training class distribution

```python
from collections import Counter
print("Original:", Counter(y_train))
```

### Random oversampling

```python
# Random Oversampling
from imblearn.over_sampling import RandomOverSampler

ros = RandomOverSampler(random_state=42)
X_ros, y_ros = ros.fit_resample(X_train, y_train)
print(Counter(y_ros))
```

### Random undersampling

```python
# Random Undersampling
from imblearn.under_sampling import RandomUnderSampler

rus = RandomUnderSampler(random_state=42)
X_rus, y_rus = rus.fit_resample(X_train, y_train)
print(Counter(y_rus))
```

### SMOTE

```python
# SMOTE
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X_sm, y_sm = smote.fit_resample(X_train, y_train)
print(Counter(y_sm))
```

### Tomek Links

```python
# TOMEK LINKS
from imblearn.under_sampling import TomekLinks

tl = TomekLinks()
X_tl, y_tl = tl.fit_resample(X_train, y_train)
print(Counter(y_tl))
```

### ADASYN

```python
# ADASYN
from imblearn.over_sampling import ADASYN

ada = ADASYN(random_state=42)
X_ada, y_ada = ada.fit_resample(X_train, y_train)
print(Counter(y_ada))
```

### SMOTE and Tomek Links combined

```python
# SMOTE + TOMEK Links
from imblearn.combine import SMOTETomek

smt = SMOTETomek(random_state=42)
X_smt, y_smt = smt.fit_resample(X_train, y_train)
print(Counter(y_smt))
```

## Key Learnings

- Recognized how a model can favour the majority class when class counts are unequal.
- Checked class distribution before balancing.
- Learned different techniques for balancing classes, including synthetic sample generation and removing samples.
- Used stratified splitting to preserve class proportions in train and test data.
