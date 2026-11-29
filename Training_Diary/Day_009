# Day 09 – Automated Exploratory Data Analysis (EDA)

## Topics Covered

- Automated dataset profiling with ydata-profiling
- Generating an HTML profiling report
- Automated analysis with Sweetviz
- Comparing training and testing datasets using Sweetviz
- Interactive data exploration using D-Tale

## Practice Tasks and Code

Automated EDA tools quickly summarize a dataset, show distributions, missing values, correlations, and other useful information through reports and interactive interfaces.

### Connecting Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

### Loading student dataset

```python
import pandas as pd

df = pd.read_csv("/content/drive/MyDrive/student_dataset.csv")
```

### Creating a ydata-profiling report

```python
# pip install ydata-profiling

from ydata_profiling import ProfileReport
import pandas as pd

profile = ProfileReport(
    df,
    title="Student Dataset Profiling Report",
    explorative=True
)

profile.to_file("student_report.html")
```

### Generating a Sweetviz report

```python
# pip install sweetviz

import sweetviz as sv

report = sv.analyze(df)

report.show_html("sweetviz_student_report.html")
```

### Comparing train and test data with Sweetviz

```python
from sklearn.model_selection import train_test_split

train_df, test_df = train_test_split(
    df, test_size=0.2, random_state=42
)
report = sv.compare([train_df, "Train"],
                    [test_df, "Test"])
report.show_notebook()
```

### Launching D-Tale for interactive exploration

```python
# pip install ydata-profiling
# pip install -U plotly i.e. to a version of 6.1.1 or later
import dtale

d = dtale.show(df)
print(d._main_url)
```

## Key Learnings

- Used automated EDA libraries to generate reports instead of inspecting every column manually.
- Created HTML reports with ydata-profiling and Sweetviz.
- Compared train and test datasets with Sweetviz.
- Opened an interactive D-Tale view of the dataset.
