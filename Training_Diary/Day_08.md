# Day 08 – Pattern Detection and Anomaly Identification

## Topics Covered

- Pattern detection in datasets
- Group-by analysis: average CGPA by department
- Scatter plot: Attendance versus CGPA
- Z-score method for identifying unusual values
- Pivot tables for placement-rate comparisons by department and semester
- K-Means clustering
- IQR method and boxplots for outlier detection
- Isolation Forest anomaly detection

## Practice Tasks and Code

Pattern detection identifies recurring relationships, trends, and groupings in data. Anomaly identification looks for observations that differ noticeably from the general pattern.

### Connecting Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

### Loading cleaned dataset

```python
import pandas as pd

df = pd.read_csv("/content/drive/MyDrive/student_cleaned.csv")
```

### Previewing the data

```python
df.head()
```

### Average CGPA by department

```python
avg_cgpa = df.groupby("Department")["CGPA"].mean()
print(avg_cgpa)
```

### Attendance versus CGPA scatter plot

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.scatterplot(data=df, x="Attendance", y="CGPA")
plt.title("Attendance vs CGPA")
plt.show()
```

### Z-score anomaly detection

```python
from scipy.stats import zscore

df["CGPA_z"] = zscore(df["CGPA"])
anomalies = df[df["CGPA_z"].abs() > 3]
print(anomalies[["Student_ID", "CGPA", "CGPA_z"]])
```

### Pivot table: placement rate by department and semester

```python
placement_pattern = pd.pivot_table(
    df,
    values="Placement_Status",
    index="Department",
    columns="Semester",
    aggfunc=lambda x: (x == "Placed").mean() * 100
)
print(placement_pattern)
```

### K-Means clustering

```python
from sklearn.cluster import KMeans

X = df[["CGPA", "Attendance"]]
kmeans = KMeans(n_clusters=3, random_state=42)
df["Cluster"] = kmeans.fit_predict(X)

print(df[["CGPA", "Attendance", "Cluster"]].head())
```

### IQR-based outlier detection

```python
Q1 = df["CGPA"].quantile(0.25)
Q3 = df["CGPA"].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers = df[(df["CGPA"] < lower) | (df["CGPA"] > upper)]
print(outliers)
```

### Visualizing CGPA outliers with a boxplot

```python
sns.boxplot(y=df["CGPA"])
plt.title("Boxplot of CGPA")
plt.show()
```

### Isolation Forest anomaly detection

```python
# contamination refers to the proportion of outliers or anomilies expected in the dataset. 0.05 means 5% it ranks the top 5% of points with highest anamoly
from sklearn.ensemble import IsolationForest

X = df[["CGPA", "Attendance", "Study_Hours"]]

iso = IsolationForest(contamination=0.05, random_state=42)
df["Anomaly"] = iso.fit_predict(X)

anomalies = df[df["Anomaly"] == -1]
print(anomalies[["Student_ID", "CGPA", "Attendance", "Study_Hours"]])
```

## Key Learnings

- Used grouping and visualizations to discover relationships and trends in student data.
- Calculated z-scores and flagged values with absolute z-score greater than 3.
- Built a pivot table to compare placement rates by department and semester.
- Applied K-Means to group students based on CGPA and Attendance.
- Practised IQR and Isolation Forest methods for identifying potential anomalies.
