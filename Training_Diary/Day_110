# Day 11 – Supervised Learning: Naïve Bayes, KNN and SVM

## Topics Covered

- Naïve Bayes and Bayes' Theorem
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- Model training, testing and evaluation
- Comparison of classification algorithms

## Practice Tasks and Code

## Linear Regression Diagramatic Representation

[Image omitted from Markdown conversion]

Naïve Bayes is a probabilistic supervised learning algorithm based on Bayes' Theorem.

It predicts the class that has the highest probability given the input features.

P(A) – Prior probability (what we believe before seeing evidence)
P(B|A) – Likelihood (how likely the evidence is if A is true)
P(B) – Overall probability of the evidence
P(A|B) – Posterior probability (updated belief after seeing the evidence)

Advantages
Very Fast

Works well on small datasets

Easy to implement

Excellent for text classification

Disadvantages

Assumes features are independent

Lower accuracy when features are highly correlated

Sensitive to rare categories

[Image omitted from Markdown conversion]

```python
from google.colab import drive
drive.mount('/content/drive')
```

```python
import pandas as pd

df = pd.read_csv("/content/drive/MyDrive/Teen_Mental_Health_Dataset.csv")
```

```python
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
```

```python
features = [
    "daily_social_media_hours",
    "sleep_hours",
    "academic_performance",
    "stress_level",
    "anxiety_level",
    "addiction_level"
]

X = df[features]
y = df["depression_label"]
```

```python
# 80% → Training
# 20% → Testing
# random_state = 42 → Same split every time
# Stratify helps to maintain the class balance
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
```

```python
nb_model = GaussianNB()
nb_model.fit(X_train, y_train)
nb_prediction = nb_model.predict(X_test)
print("Naive Bayes Accuracy")

print(accuracy_score(y_test, nb_prediction))
print(classification_report(
    y_test,
    nb_prediction
))
print(confusion_matrix(
    y_test,
    nb_prediction
))
```

```python
new_data = [[
    7,
    5,
    6,
    8,
    7,
    9
]]

prediction = nb_model.predict(new_data)

if prediction[0] == 1:
    print("Depressed")
else:
    print("Not Depressed")
```

KNN predicts the class by looking at the K nearest neighbors.

Advantages

Simple

No Training

Easy

Works well for small datasets

Disadvantages

Slow for large datasets

Sensitive to scaling

Sensitive to noise

[Image omitted from Markdown conversion]

```python
knn = KNeighborsClassifier(
    n_neighbors=5
)
knn.fit(
    X_train,
    y_train
)
knn_prediction = knn.predict(X_test)
print("KNN Accuracy")

print(
    accuracy_score(
        y_test,
        knn_prediction
    )
)
print(
classification_report(
    y_test,
    knn_prediction
))
print(
confusion_matrix(
    y_test,
    knn_prediction
))
```

```python
new_data = [[
    7,
    5,
    6,
    8,
    7,
    9
]]

prediction = knn.predict(new_data)
if prediction[0] == 1:
    print("Depressed")
else:
    print("Not Depressed")
```

SVM finds the best boundary that separates different classes.

Advantages

High Accuracy

Works well for High Dimensional Data

Effective on Small Dataset

Good for Text Classification

Disadvantages

Slow on Very Large Dataset

Needs Scaling

Parameter Selection Difficult

[Image omitted from Markdown conversion]

```python
svm = SVC(
    kernel="linear"
)
svm.fit(
    X_train,
    y_train
)
svm_prediction = svm.predict(
    X_test
)
print("SVM Accuracy")

print(
accuracy_score(
    y_test,
    svm_prediction
))
print(
classification_report(
    y_test,
    svm_prediction
))
print(
confusion_matrix(
    y_test,
    svm_prediction
))
```

```python
new_data = [[
    7,
    5,
    6,
    8,
    7,
    9
]]

prediction = svm.predict(new_data)

if prediction[0] == 1:
    print("Depressed")
else:
    print("Not Depressed")
```

```python
results = pd.DataFrame({
    "Algorithm": [
        "Naive Bayes",
        "KNN",
        "SVM"
    ],
    "Accuracy": [
        accuracy_score(y_test, nb_prediction),
        accuracy_score(y_test, knn_prediction),
        accuracy_score(y_test, svm_prediction)
    ]
})

print(results)
```

| Feature               | Naïve Bayes                   | KNN                                | SVM                        |
| --------------------- | ----------------------------- | ---------------------------------- | -------------------------- |
| Learning Type         | Probability-based             | Distance-based                     | Boundary-based             |
| Main Idea             | Highest probability wins      | Majority vote of nearest neighbors | Best separating hyperplane |
| Training Speed        | Very Fast                     | Almost none (lazy learner)         | Moderate                   |
| Prediction Speed      | Fast                          | Slow (checks neighbors each time)  | Fast                       |
| Works Best For        | Text, spam, medical diagnosis | Small datasets                     | High-dimensional datasets  |
| Needs Feature Scaling | No (usually)                  | Yes                                | Yes                        |
| Sensitive to Noise    | Moderate                      | High                               | Moderate                   |

| Situation                    | Best Algorithm    |
| ---------------------------- | ----------------- |
| Spam Detection               | Naïve Bayes       |
| Email Classification         | Naïve Bayes       |
| Student Placement Prediction | KNN or SVM        |
| Medical Diagnosis            | Naïve Bayes / SVM |
| Image Classification         | SVM               |
| Face Recognition             | SVM               |
| Recommendation Systems       | KNN               |

## Key Learnings

- The notebook covers naïve Bayes and Bayes' Theorem.
- The notebook covers k-Nearest Neighbors (KNN).
- The notebook covers support Vector Machine (SVM).
- The notebook covers model training, testing and evaluation.
- The notebook covers comparison of classification algorithms.
