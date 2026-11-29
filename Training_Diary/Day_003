# Day 03 – Data Analysis and Feature Engineering

## Topics Covered

- Dataset shape, unique values, number of unique categories, and value counts
- Univariate analysis: mean, mode, median, minimum, and maximum
- Bivariate analysis and grouping data with `groupby()`
- Multivariate analysis
- Crosstab and correlation
- Sorting and filtering records
- Feature engineering by creating new columns

## Practice Tasks and Code

## Loading and Exploring the Dataset

```python
from google.colab import drive
drive.mount('/content/drive')
```

```python
import pandas as pd

df = pd.read_csv("/content/drive/MyDrive/student_dataset.csv")
```

```python
df.shape
```

```python
df["Department"].unique()
```

```python
df["Department"].nunique()
```

```python
df["Department"].value_counts()
```

```python
df["City"].value_counts()
```

```python
df["Gender"].value_counts()
```

```python
df["Placement_Status"].value_counts()
```

## Univariate Analysis (One Variable)

```python
print(df["CGPA"].mean())
print(df["CGPA"].mode())
print(df["CGPA"].median())
print(df["CGPA"].max())
print(df["CGPA"].min())
```

## Bivariate Analysis (Two Variables)

```python
# groupby(): method in pandas splits a DataFrame into distinct groups based on one or more column values
# Departments vs Average CGPA
df.groupby("Department")["CGPA"].mean()
```

```python
# Department VS Attendance
df.groupby("Department")["Attendance"].mean()
```

```python
#Placement Vs CGPA
df.groupby("Placement_Status")["CGPA"].mean()
```

```python
# Average Study Hours
df.groupby("Department")["Study_Hours"].mean()
```

## Multivariate Analysis

```python
df.groupby("Department")[["CGPA","Attendance"]].mean()
```

## Crosstab and Correlation

```python
# Crosstab: It provides a tabular summary that shows the frequency
#distribution or raw count of how often combinations of
# specific categories appear together in the dataset.
pd.crosstab(df["Department"],
            df["Placement_Status"])
```

```python
# It determines how strongly and in what direction two variables tend to change together.
# 1.0 (Perfect Positive Correlation): As one variable increases, the other increases proportionally.
# -1.0 (Perfect Negative Correlation): As one variable increases, the other decreases proportionally.
# 0.0 (No Linear Correlation): The movement of one variable does not predict the movement of the other.
corr = df.corr(numeric_only=True)

corr
```

## Sorting and Filtering Data

```python
# Highest CGPA
df.sort_values(by="CGPA",
ascending=False)
```

```python
# Lowest Attenance on top
df.sort_values(by="Attendance")
```

```python
# Top 10 according to CGPA
df.nlargest(10,"CGPA")
```

```python
# Students with CGPA > 9
df[df["CGPA"]>9]
```

```python
# Placed students
df[df["Placement_Status"]=="Placed"]
```

```python
df[df["Hostel"]=="Yes"]
```

```python
df[df["City"]=="Delhi"]
```

## Feature Engineering

```python
# Feature Engineering
#  Generating entirely new variables from existing data. For example, extracting "Day of the Week" and "Is Holiday" columns from raw date
df["Excellent"]=df["CGPA"]>=9

df.head()
```

```python
df["Scholarship"]=(
    (df["CGPA"]>=8.5)&
    (df["Attendance"]>=90)
)

df.head()
```

## Key Learnings

- Basic exploration helps understand the size and categories of a dataset.
- Statistical measures summarize one variable, while grouping helps compare variables.
- Crosstabs and correlation help examine relationships.
- Sorting and filtering make it easier to locate specific records.
- Feature engineering creates useful information from existing columns.
