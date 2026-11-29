# Day 20 - Explainable ML and a Small Model App
## Learning goals

- Distinguish a global feature-importance summary from an explanation of one prediction.
- Understand the roles of SHAP and LIME at a beginner level.
- Build a small Streamlit interface that collects inputs and displays a model prediction.

## 1. Why explain a model?

A model can return a prediction without showing a person how it reached that result. Explainability tools help inspect patterns the model used. A global view summarizes behavior across many examples; a local view focuses on one example.

| Tool or view | What it summarizes | Main caution |
| --- | --- | --- |
| Tree feature importance | Which features the tree model used for splits. | Can be misleading when features are correlated. |
| SHAP | Feature contributions relative to a reference expectation. | Contribution is not a real-world cause. |
| LIME | A simple local model that approximates one prediction nearby. | The local approximation can vary by settings and sample. |

SHAP can be used for both global summaries and individual explanations. For example, a bar or beeswarm plot summarizes patterns across examples, while a waterfall plot shows how feature contributions move one prediction from a baseline to its output.

> **Read explanations carefully:** An explanation describes how a trained model behaved on the supplied data. It does not prove that a feature causes the outcome, and it does not make a health prediction suitable for diagnosis or treatment.

## 2. A SHAP example

This example uses the generic `shap.Explainer` interface. It explains the positive-class probabilities returned by `predict_proba` and selects output index 1. If your model uses a different class order, inspect its class labels before interpreting the plot.

```python
import shap

# model should already be fitted; X_train and X_test use the same columns
background = X_train.sample(n=min(50, len(X_train)), random_state=42)
explainer = shap.Explainer(model.predict_proba, background)
explanations = explainer(X_test.iloc[:20])

# For a binary classifier, column 1 is the positive class probability
positive_class = explanations[:, :, 1]

# Global view, then one local example
shap.plots.bar(positive_class)
shap.plots.waterfall(positive_class[0])
```

Begin with a small sample because some explainers can take longer as the dataset grows. If your model or installed SHAP version returns a different output shape, check its documentation and select the class you intend to explain.

## 3. Save a model for a small app

A simple app can ask for feature values, arrange them in the same order used during training, and call the model's prediction method. Save the trained model after fitting. For a real project, save preprocessing and the model together as a pipeline so the same transformations are applied at prediction time.

```python
import joblib

joblib.dump(model, "model.joblib")
```

## 4. Minimal Streamlit prediction page

The following is a teaching sketch for a model trained with the same six course features. It demonstrates input collection and prediction only. It does not upload data to a service or make a medical recommendation.

```python
import joblib
import pandas as pd
import streamlit as st

model = joblib.load("model.joblib")
features = [
    "daily_social_media_hours",
    "sleep_hours",
    "academic_performance",
    "stress_level",
    "anxiety_level",
    "addiction_level",
]

st.title("Student Wellbeing Model Demo")
st.caption("Educational demo only - not a diagnosis")

values = [
    st.number_input(name, value=0.0)
    for name in features
]
row = pd.DataFrame([values], columns=features)

if st.button("Run demo prediction"):
    prediction = model.predict(row)[0]
    st.write("Model output:", prediction)
```

Save the app as `app.py` beside `model.joblib`, install Streamlit if needed, and run:

```text
streamlit run app.py
```

## Project checklist

- Use the exact same feature names, order, and preprocessing used while fitting the model.
- Explain the dataset source, target definition, limitations, and evaluation metrics.
- Do not publish private data, credentials, or a model that contains sensitive information.
- Describe a demo output as a model prediction, not a fact about a person.

## Practice

Add a second display to the app that shows a probability with `predict_proba`, if the trained model supports it. Explain why a probability is not the same as certainty. Then add a chart of global feature importance for a tree-based model.

> **Uncertainty:** This is a useful bridge into the later notebooks, but the available files cannot establish that these were the actual Day 20 topics. The later project notebooks already demonstrate some of these tools.
