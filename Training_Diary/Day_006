# Day 06 – Dimensionality Reduction using PCA

## Topics Covered

- High-dimensional data and problems caused by using too many features
- Principal Component Analysis (PCA)
- Standardizing features before PCA
- Reducing five selected features to two principal components
- Explained variance ratio and cumulative explained variance
- Visualizing the PCA projection and real-world applications

## Practice Tasks and Code

Principal Component Analysis (PCA) is a dimensionality-reduction technique that converts correlated features into a smaller set of components while retaining as much information (variance) as possible.

### Importing libraries

```python
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
```

### Connecting Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

### Loading dataset

```python
import pandas as pd

df = pd.read_csv("/content/drive/MyDrive/student_dataset.csv")
```

### Selecting features

```python
features = [
    "Age",
    "CGPA",
    "Attendance",
    "Study_Hours",
    "Backlogs"
]

X = df[features].dropna()
```

### Standardizing the features

```python
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)
```

### Applying PCA with two components

```python
pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)
```

### Creating a DataFrame for principal components

```python
pca_df = pd.DataFrame(
    X_pca,
    columns=["PC1","PC2"]
)

print(pca_df.head())
# They are new coordinates that summarize the information
# from the original six features. Each row still represents one student, but in a reduced feature space.
```

### Explained variance ratio

```python
print(pca.explained_variance_ratio_)
```

### Cumulative explained variance

```python
import numpy as np

cumulative = np.cumsum(
    pca.explained_variance_ratio_
)

print(cumulative)
```

### Plotting PCA projection

```python
import matplotlib.pyplot as plt

plt.figure(figsize=(8,6))

plt.scatter(
    pca_df["PC1"],
    pca_df["PC2"]
)

plt.title("PCA Projection of Student Dataset")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.grid(True)

plt.show()

# Every point represents one student.
# Students close together have similar characteristics.
# Students far apart are different.
```

## Key Learnings

- Understood why many features can increase computation and sometimes reduce model performance.
- Learned that PCA creates new components that summarize correlated information while retaining variance.
- Scaled the selected features before applying PCA.
- Explored explained variance and visualized students in a two-component space.
