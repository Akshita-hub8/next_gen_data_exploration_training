# Day 05 – Feature Engineering

## Topics Covered

- Feature engineering and why it improves machine-learning data
- Feature creation: Performance Score, Backlog Ratio, Study Efficiency
- Feature transformation and log transformation of Family Income
- Feature scaling: StandardScaler and MinMaxScaler
- Encoding categorical variables: one-hot encoding and label encoding
- Binning: converting attendance into Low, Medium, and High levels

## Practice Tasks and Code

Feature engineering transforms raw data into useful features that can help machine-learning models learn patterns more effectively.

### Loading the dataset

```python
from google.colab import drive
drive.mount('/content/drive')
```

### Reading the student dataset

```python
import pandas as pd

df = pd.read_csv("/content/drive/MyDrive/student_dataset.csv")
```

### Feature creation: Performance Score

```python
df["Performance_Score"] = df["CGPA"] * df["Attendance"]
df.head()
```

### Feature creation: Backlog Ratio

```python
df["Backlog_Ratio"] = df["Backlogs"]/df["Semester"]
df.head()
```

### Feature creation: Study Efficiency

```python
df["Study_Efficiency"] = df["CGPA"]/df["Study_Hours"]
df.head()
```

### Visualizing Family Income

```python
import matplotlib.pyplot as plt
import seaborn as sns
plt.figure(figsize=(8,5))

plt.hist(df["Family_Income"].dropna(),
         edgecolor="black")

plt.title("Distribution of Student Family Income")
plt.xlabel("Family_Income")
plt.ylabel("Number of Students")

plt.show()
```

### Log transformation of Family Income

```python
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns
plt.figure(figsize=(8,5))

plt.hist(np.log(df["Family_Income"]),
         edgecolor="black")

plt.title("Distribution of Student Family Income")
plt.xlabel("Family_Income")
plt.ylabel("Number of Students")

plt.show()
```

### Standard scaling

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

df[["CGPA","Attendance"]] = scaler.fit_transform(
df[["CGPA","Attendance"]]
)
df.head()
```

### Min-max scaling

```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()

df["CGPA"] = scaler.fit_transform(df[["CGPA"]])
df.head()
```

### One-hot encoding Department

```python
pd.get_dummies(df,
columns=["Department"])
```

### Label encoding Placement Status

```python
# Placed =1, Not Placed = 0
from sklearn.preprocessing import LabelEncoder

encoder = LabelEncoder()

df["Placement_Status"] = encoder.fit_transform(df["Placement_Status"])

print(df[["Placement_Status"]].head())
```

### Binning Attendance

```python
df["Attendance_Level"] = pd.cut(
df["Attendance"],
bins=[0,70,85,100],
labels=["Low",
"Medium",
"High"]
)
df["Attendance_Level"]
```

## Key Learnings

- Created new features from existing columns to make information more useful for analysis and machine learning.
- Observed how log transformation can change a skewed distribution.
- Practised standardization and min-max scaling.
- Converted categorical values into numerical representations and grouped attendance into categories.
