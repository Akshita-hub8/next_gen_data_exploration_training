# Day 10 – Supervised Learning: Classification and Regression

## Topics Covered

- Supervised learning and labelled data
- Classification versus regression
- Training and testing a model
- Logistic Regression for student placement prediction
- Predicting placement for sample students
- Applying Logistic Regression to a mental-health dataset
- Prediction and probability for user-entered values

## Practice Tasks and Code

Supervised learning trains a model using inputs and their known outputs (labels), allowing it to predict outputs for new examples. Classification predicts categories, while regression predicts continuous numerical values.

### Connecting Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

### Loading and preparing student placement data

```python
import pandas as pd

df = pd.read_csv("/content/drive/MyDrive/student_cleaned.csv")
df["Placement_Status"] = df["Placement_Status"].str.title()
```

### Training Logistic Regression and evaluating accuracy

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# Convert target to 0/1
df["Placement_Status"] = (
    df["Placement_Status"]
    .astype(str)
    .str.strip()
    .map({"Placed": 1, "Not Placed": 0})
)

# Select a few features
X = df[["CGPA", "Attendance", "Study_Hours"]]
y = df["Placement_Status"]

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train the model
model = LogisticRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
```

### Prediction for a sample student profile 1

```python
new_student = [[8.5, 90, 4]]  # [CGPA, Attendance, Study_Hours]
prediction = model.predict(new_student)[0]

if prediction == 1:
    print("Predicted: Placed")
else:
    print("Predicted: Not Placed")
```

### Prediction for a sample student profile 2

```python
new_student = [[6.2, 90, 3]]  # [CGPA, Attendance, Study_Hours]
prediction = model.predict(new_student)[0]

if prediction == 1:
    print("Predicted: Placed")
else:
    print("Predicted: Not Placed")
```

### Prediction for a sample student profile 3

```python
new_student = [[5, 40, 4]]  # [CGPA, Attendance, Study_Hours]
prediction = model.predict(new_student)[0]

if prediction == 1:
    print("Predicted: Placed")
else:
    print("Predicted: Not Placed")
```

### Prediction for a sample student profile 4

```python
new_student = [[8.0, 85, 4]]  # [CGPA, Attendance, Study_Hours]
prediction = model.predict(new_student)[0]

if prediction == 1:
    print("Predicted: Placed")
else:
    print("Predicted: Not Placed")
```

### Loading the Teen Mental Health dataset

```python
import pandas as pd

df_new = pd.read_csv("/content/drive/MyDrive/Teen_Mental_Health_Dataset.csv")
```

### Training Logistic Regression on mental-health data

```python
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

X = df_new[["daily_social_media_hours","sleep_hours","academic_performance","stress_level",
    "anxiety_level",
    "addiction_level"]]
y = df_new["depression_label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model1 = LogisticRegression(max_iter=1000)
model1.fit(X_train, y_train)

y_pred = model1.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
```

### Interactive prediction using input values

```python
social_media = float(input("Daily social media hours: "))
sleep = float(input("Sleep hours: "))
academic = float(input("Academic performance: "))
stress = float(input("Stress level: "))
anxiety = float(input("Anxiety level: "))
addiction = float(input("Addiction level: "))

new_data = [[social_media, sleep, academic,
             stress, anxiety, addiction]]

prediction = model1.predict(new_data)[0]
probability = model1.predict_proba(new_data)[0][1]

if prediction == 1:
    print(f"Predicted: Depressed (probability = {probability:.2f})")
else:
    print(f"Predicted: Not Depressed (probability = {1-probability:.2f})")
```

## Key Learnings

- Understood supervised learning as learning from examples with known labels.
- Distinguished classification (categories) from regression (continuous numbers).
- Prepared data, split it into training and testing sets, trained Logistic Regression, and evaluated accuracy.
- Used the model to predict placement status for sample student profiles.
- Applied the same workflow to another dataset and generated a prediction with probability.
