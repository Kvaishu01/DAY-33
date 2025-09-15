import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns

st.set_page_config(page_title="Perceptron Classifier", layout="centered")
st.title("🤖 Day 33 — Perceptron Algorithm: Classic Linear Classifier")

# Generate synthetic binary dataset
@st.cache_data
def generate_data(n_samples=300, random_state=42):
    X, y = make_classification(
        n_samples=n_samples,
        n_features=2,  # for easy visualization
        n_informative=2,
        n_redundant=0,
        n_classes=2,
        random_state=random_state
    )
    return X, y

X, y = generate_data()
df = pd.DataFrame(X, columns=["Feature 1", "Feature 2"])
df["Target"] = y

st.subheader("📂 Sample Data")
st.dataframe(df.head())

# Train Perceptron
st.subheader("⚙️ Model Training")
max_iter = st.slider("Max Iterations", 100, 2000, 1000, step=100)
eta0 = st.number_input("Learning Rate (eta0)", min_value=0.001, max_value=1.0, value=0.1, step=0.01)

model = Perceptron(max_iter=max_iter, eta0=eta0, random_state=42)
model.fit(X, y)

# Predictions
y_pred = model.predict(X)
acc = accuracy_score(y, y_pred)

st.success(f"✅ Model trained with Accuracy: {acc:.3f}")

# Classification Report
st.subheader("📊 Classification Report")
report = classification_report(y, y_pred, target_names=["Class 0", "Class 1"], output_dict=True)
st.dataframe(pd.DataFrame(report).transpose())

# Confusion Matrix
st.subheader("🔎 Confusion Matrix")
cm = confusion_matrix(y, y_pred)
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Class 0", "Class 1"], yticklabels=["Class 0", "Class 1"], ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
st.pyplot(fig)

# Decision Boundary
st.subheader("📈 Decision Boundary")
fig, ax = plt.subplots()
colors = np.array(["red", "blue"])
ax.scatter(X[:, 0], X[:, 1], c=colors[y], s=30, label="Data Points")

# Plot decision boundary
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                     np.linspace(y_min, y_max, 200))
Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)
ax.contourf(xx, yy, Z, alpha=0.2, cmap="bwr")
st.pyplot(fig)

st.info("The Perceptron is a **linear classifier**, one of the earliest neural network models.")
