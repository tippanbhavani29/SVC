import streamlit as st
import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import requests

from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler, LabelEncoder

# --------------------------------------------------
# Logger
# --------------------------------------------------
def log(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}")

# --------------------------------------------------
# Session State
# --------------------------------------------------
if "df_clean" not in st.session_state:
    st.session_state.df_clean = None

# --------------------------------------------------
# Folder Setup
# --------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CLEAN_DIR = os.path.join(BASE_DIR, "data", "cleaned")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(CLEAN_DIR, exist_ok=True)

log("Application Started")

# --------------------------------------------------
# Page Config
# --------------------------------------------------
st.set_page_config(page_title="END-TO-END SVM", layout="wide")
st.title("🔍 END-TO-END SVM PLATFORM")

# --------------------------------------------------
# Sidebar: SVM Settings
# --------------------------------------------------
st.sidebar.header("⚙️ SVM Settings")
kernel = st.sidebar.selectbox("Kernel", ["linear", "rbf", "poly", "sigmoid"])
C = st.sidebar.slider("C (Regularization)", 0.01, 10.0, 1.0)
gamma = st.sidebar.selectbox("Gamma", ["scale", "auto"])

log(f"SVM Settings → kernel={kernel}, C={C}, gamma={gamma}")

# --------------------------------------------------
# Step 1: Data Ingestion
# --------------------------------------------------
st.header("Step 1: Data Ingestion")

option = st.radio("Choose Data Source", ["Download Dataset", "Upload CSV"])
df = None

if option == "Download Dataset":
    if st.button("Download Iris Dataset"):
        url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
        response = requests.get(url)
        raw_path = os.path.join(RAW_DIR, "iris.csv")
        with open(raw_path, "wb") as f:
            f.write(response.content)
        df = pd.read_csv(raw_path)
        st.success("Iris dataset downloaded")
        log("Iris dataset downloaded")

if option == "Upload CSV":
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file:
        raw_path = os.path.join(RAW_DIR, uploaded_file.name)
        df = pd.read_csv(uploaded_file)
        df.to_csv(raw_path, index=False)
        st.success("CSV uploaded successfully")
        log("CSV uploaded")

# --------------------------------------------------
# Step 2: EDA
# --------------------------------------------------
if df is not None:
    st.header("Step 2: Exploratory Data Analysis")
    st.dataframe(df.head())
    st.write("Shape:", df.shape)
    st.write("Missing Values:", df.isnull().sum())

    fig, ax = plt.subplots()
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

# --------------------------------------------------
# Step 3: Data Cleaning
# --------------------------------------------------
if df is not None:
    st.header("Step 3: Data Cleaning")
    strategy = st.selectbox("Missing Value Strategy", ["Mean", "Median", "Drop Rows"])
    df_clean = df.copy()

    if strategy == "Drop Rows":
        df_clean.dropna(inplace=True)
    else:
        for col in df_clean.select_dtypes(include=np.number):
            if strategy == "Mean":
                df_clean[col].fillna(df_clean[col].mean(), inplace=True)
            else:
                df_clean[col].fillna(df_clean[col].median(), inplace=True)

    st.session_state.df_clean = df_clean
    st.success("Data cleaned successfully")

# --------------------------------------------------
# Step 4: Save Cleaned Dataset
# --------------------------------------------------
st.header("Step 4: Save Cleaned Dataset")

if st.button("Save Cleaned Dataset"):
    if st.session_state.df_clean is None:
        st.error("No cleaned dataset available")
    else:
        filename = f"cleaned_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        path = os.path.join(CLEAN_DIR, filename)
        st.session_state.df_clean.to_csv(path, index=False)
        st.success("Cleaned dataset saved")
        log(f"Saved cleaned dataset: {path}")

# --------------------------------------------------
# Step 5: Load Cleaned Dataset
# --------------------------------------------------
st.header("Step 5: Load Cleaned Dataset")

clean_files = os.listdir(CLEAN_DIR)

if clean_files:
    selected_file = st.selectbox("Select dataset", clean_files)
    df_model = pd.read_csv(os.path.join(CLEAN_DIR, selected_file))
    st.dataframe(df_model.head())
else:
    st.warning("No cleaned datasets found")
    st.stop()

# --------------------------------------------------
# Step 6: Train SVM
# --------------------------------------------------
st.header("Step 6: Train SVM")

target = st.selectbox("Select Target Column", df_model.columns)

X = df_model.drop(columns=[target])
y = df_model[target]

if y.dtype == "object":
    y = LabelEncoder().fit_transform(y)

X = X.select_dtypes(include=np.number)

if X.empty:
    st.error("No numeric features available")
    st.stop()

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = SVC(kernel=kernel, C=C, gamma=gamma)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
st.success(f"Accuracy: {acc:.4f}")

# Confusion Matrix
st.subheader("Confusion Matrix")
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
st.pyplot(fig)

# Classification Report
st.subheader("Classification Report")
st.text(classification_report(y_test, y_pred))
