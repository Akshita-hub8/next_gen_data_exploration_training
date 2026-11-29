# Day 04 – Data Visualization

## Topics Covered

- Purpose of data visualization and chart selection
- Matplotlib and Seaborn
- Histogram, KDE, boxplot, count plot, bar plot, pie chart, line plot, violin plot, scatter plot, heatmap, pairplot, and area chart
- Visualizing distributions, comparisons, trends, and relationships
- Correlation between numerical variables

## Practice Tasks and Code

## Loading and Preparing Data

```python
from google.colab import drive
drive.mount('/content/drive')
```

```python
import pandas as pd

df = pd.read_csv("/content/drive/MyDrive/student_dataset.csv")
```

```python
df = df.drop_duplicates()

df["Gender"] = df["Gender"].str.title()
df["Department"] = df["Department"].str.upper()
df["Placement_Status"] = df["Placement_Status"].str.title()
```

```python
df.head()
```

## Histogram – CGPA and Attendance

```python
# plt: alias name for Matplotlib pyplot module
# figure(): Creates a new plotting canvas (figure), its like a blank page where the graph will be drawn
# figsize(): it specifies the width and height of figure (width,height) in inches
# hist(): to create the histogram
# Selects the CGPA column from the DataFrame.
# dropna(): Removes all missing (NaN) values before plotting.
# bins: Divides the data into 10 intervals (groups).
# e.g. 5.0 to 10.0 is range it converts into 10 interval
# 5.0 to 5.5, 5.5 to 6.0 and so on
# edgecolor: Adds a black border around every bar, it can be blue, red, green
# title: Adds a title at the top of the graph.
# xlabel(): Labels the X-axis.
# ylabel(): Labels the y-axis
# show(): Displays the graph.

import matplotlib.pyplot as plt
import seaborn as sns
plt.figure(figsize=(8,5))

plt.hist(df["CGPA"].dropna(),
         bins=10,
         edgecolor="black")

plt.title("Distribution of Student CGPA")
plt.xlabel("CGPA")
plt.ylabel("Number of Students")

plt.show()
```

```python
plt.figure(figsize=(8,5))

plt.hist(df["Attendance"].dropna(),
         bins=10,
         edgecolor="blue")

plt.title("Attendance Distribution")
plt.xlabel("Attendance")
plt.ylabel("Students")

plt.show()
```

## Study Hours Distribution with KDE

```python
# KDE: The smooth curve (Kernel Density Estimate) gives a continuous estimate
#of the data distribution, making it easier to see where values are concentrated.
plt.figure(figsize=(8,5))

sns.histplot(
    df["Study_Hours"],
    kde=True,
    bins=10
)

plt.title("Study Hours Distribution")

plt.show()
```

## Boxplot

```python
# Middle line = Median
# Box = Middle 50% of values
# Dots outside whiskers = Outliers

plt.figure(figsize=(6,4))

sns.boxplot(y=df["CGPA"])

plt.title("CGPA Boxplot")

plt.show()
```

## Count Plots

```python
# Count Plots (Categorical Data)

plt.figure(figsize=(8,5))

sns.countplot(data=df,
              x="Department")

plt.title("Students in Each Department")

plt.show()
```

```python
sns.countplot(
    data=df,
    x="Placement_Status"
)

plt.show()
```

## Bar Plots – Average CGPA and Attendance

```python
# Bar Plots (Aggregated Data)

dept_cgpa = df.groupby("Department")["CGPA"].mean().reset_index()

sns.barplot(
    data=dept_cgpa,
    x="Department",
    y="CGPA"
)

plt.title("Average CGPA by Department")

plt.show()
```

```python
dept_att = df.groupby("Department")["Attendance"].mean().reset_index()

sns.barplot(
    data=dept_att,
    x="Department",
    y="Attendance"
)

plt.show()
```

## Pie Chart – Placement Status

```python
# autopct stands for automatic percentage
# % Starts the formatting instruction.
# 1 means Minimum width of the displayed number.
# .1 Show 1 digit after the decimal point.
# f Display the value as a floating-point (decimal) number.
# %% Displays the % symbol. If you use only one %, Python treats it as part of the formatting syntax

df["Placement_Status"].value_counts().plot(kind="pie",autopct="%1.1f%%")
```

## Line Plot – Average CGPA Across Semesters

```python
# Calculate average CGPA by semester
semester_cgpa = df.groupby("Semester")["CGPA"].mean()

# Plot
plt.figure(figsize=(10,6))

plt.plot(
    semester_cgpa.index,
    semester_cgpa.values,
    marker='o',
    linewidth=2,
    linestyle='-'
)

plt.title("Average CGPA Across Semesters")
plt.xlabel("Semester")
plt.ylabel("Average CGPA")
plt.xticks(range(1,9))
plt.grid(True)

plt.show()
```

## Violin Plot

```python
# Useful when comparing distributions across categories.
sns.violinplot(
x="Department",
y="CGPA",
data=df
)
```

## Scatter Plots

```python
plt.figure(figsize=(8,5))

sns.scatterplot(
    data=df,
    x="Attendance",
    y="CGPA",
    hue="Placement_Status"
)

plt.title("Attendance vs CGPA")

plt.show()
```

```python
sns.scatterplot(
    data=df,
    x="Study_Hours",
    y="CGPA",
    hue="Department"
)

plt.show()
```

## Correlation Heatmap and Pairplot

```python
corr = df.select_dtypes(include="number").corr()

corr

plt.figure(figsize=(10,7))

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.show()
```

```python
sns.pairplot(
    df[["CGPA","Attendance","Study_Hours","Family_Income"]]
)

plt.show()
```

## Area Chart – Average CGPA by Semester

```python
# alpha is a transparency parameter in Matplotlib. It controls how transparent (or opaque) the filled area, line, bar, or marker appears.

# Remove invalid CGPA values
df = df[(df["CGPA"] >= 0) & (df["CGPA"] <= 10)]

# Calculate Average CGPA Semester-wise
semester_cgpa = df.groupby("Semester")["CGPA"].mean()

# Create Area Chart
plt.figure(figsize=(10,5))

plt.fill_between(
    semester_cgpa.index,
    semester_cgpa.values,
    alpha=0.5
)

plt.plot(
    semester_cgpa.index,
    semester_cgpa.values,
    marker='o'
)

plt.title("Average CGPA by Semester")
plt.xlabel("Semester")
plt.ylabel("Average CGPA")

plt.grid(True)

plt.show()
```

## Key Learnings

- Different chart types answer different questions about data.
- Histograms and boxplots help inspect distributions; count and bar plots compare categories.
- Line and area charts show trends, while scatter plots show relationships.
- Heatmaps and pairplots help explore correlations among numerical variables.
- Visualizations make patterns and outliers easier to understand.
