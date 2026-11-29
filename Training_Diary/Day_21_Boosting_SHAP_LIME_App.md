# Generative AI – Boosting, Explainable AI and Streamlit

## Topics Covered

- Boosting and XGBoost
- Model training and evaluation
- Feature importance
- SHAP explanations
- LIME explanations
- Streamlit prediction application
- Application deployment using ngrok

## Practice Tasks and Code

## Boosting improves learning by correcting previous mistakes. Unlike Random Forest

Random Forest

Trees work independently.

Boosting

Trees work sequentially.

Each tree learns from previous errors.

| Feature                       | SHAP                      | LIME           |
| ----------------------------- | ------------------------- | -------------- |
| Full model explanation        | ✅                         | ❌              |
| Single prediction explanation | ✅                         | ✅              |
| Local explanation             | ✅                         | ✅              |
| Global feature importance     | ✅                         | ❌              |
| Model-specific optimization   | Excellent for tree models | Model-agnostic |
| Speed                         | Slower                    | Faster         |

```python
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier
```

```python
from google.colab import drive
drive.mount('/content/drive')
```

```python
df = pd.read_csv("/content/drive/MyDrive/Teen_Mental_Health_Dataset.csv")
```

```python
label = LabelEncoder()

df["gender"] = label.fit_transform(df["gender"])

df["platform_usage"] = label.fit_transform(df["platform_usage"])

df["social_interaction_level"] = label.fit_transform(df["social_interaction_level"])
```

```python
X = df.drop("depression_label", axis=1)

y = df["depression_label"]
```

```python
X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y

)
```

```python
model = XGBClassifier(

    n_estimators=100,

    learning_rate=0.1,

    max_depth=4,

    random_state=42,

    eval_metric="logloss"

)

model.fit(X_train, y_train)
```

```python
prediction = model.predict(X_test)
```

```python
print("Accuracy")

print(accuracy_score(y_test,prediction))
print(classification_report(y_test,prediction))
print(confusion_matrix(y_test,prediction))
```

```python
importance = pd.DataFrame({

    "Feature":X.columns,

    "Importance":model.feature_importances_

})

importance = importance.sort_values(

    by="Importance",

    ascending=False

)

print(importance)
import matplotlib.pyplot as plt

plt.figure(figsize=(10,5))

plt.bar(

    importance["Feature"],

    importance["Importance"]

)

plt.xticks(rotation=45)

plt.show()
```

```python
import shap
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
shap.summary_plot(shap_values, X_test)
```

```python
shap.summary_plot(

    shap_values,

    X_test,

    plot_type="bar"

)
```

```python
student = X_test.iloc[[0]]
shap_values_student = explainer(student)
shap.plots.waterfall(

    shap_values_student[0]

)
```

```python
from lime.lime_tabular import LimeTabularExplainer
explainer = LimeTabularExplainer(

    training_data=X_train.values,

    feature_names=X.columns,

    class_names=["No Depression","Depression"],

    mode="classification"

)
exp = explainer.explain_instance(

    X_test.iloc[0],

    model.predict_proba,

    num_features=8

)
exp.show_in_notebook(show_table=True)
print(exp.as_list())
```

```python
%%writefile app.py

import streamlit as st

st.title("Teen Mental Health Predictor")

age = st.slider("Age",10,20)

stress = st.slider("Stress Level",1,10)

sleep = st.slider("Sleep Hours",1,10)

if st.button("Predict"):
    if stress>7 or sleep<5:
        st.success("High Risk")
    else:
        st.success("Low Risk")
```

```python
!pip install pyngrok -q

from pyngrok import ngrok

ngrok.set_auth_token("YOUR_NGROK_AUTH_TOKEN")
```

```python
from pyngrok import ngrok

public_url = ngrok.connect(8502)
print(public_url)
```

## Key Learnings

- The notebook covers boosting and XGBoost.
- The notebook covers model training and evaluation.
- The notebook covers feature importance.
- The notebook covers sHAP explanations.
- The notebook covers lIME explanations.
- The notebook covers streamlit prediction application.
- The notebook covers application deployment using ngrok.
