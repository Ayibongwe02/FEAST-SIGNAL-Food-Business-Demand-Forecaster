import os
for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="FEAST SIGNAL", layout="wide")

APP_DIR = Path(__file__).parent

st.markdown("# 🍲 FEAST SIGNAL")
st.subheader("Demand Forecaster for Home Chefs & Meal Prep")

# Data
TRAIN_CSV = APP_DIR / "historical_sales.csv"

@st.cache_data
def load_data():
    if TRAIN_CSV.exists():
        return pd.read_csv(TRAIN_CSV)
    st.error("No data")
    return pd.DataFrame()

data = load_data()

st.sidebar.header("Data Upload")
if uploaded := st.sidebar.file_uploader("Historical Sales"):
    data = pd.read_csv(uploaded)

if data.empty:
    st.stop()

# Train model
@st.cache_resource
def train_model(df):
    X = df.drop(columns=['portions_sold'])
    y = df['portions_sold']
    # Simple preprocessing
    model = RandomForestRegressor(random_state=42)
    model.fit(X.select_dtypes(include='number'), y)  # numeric only for simplicity
    return model

model = train_model(data)

st.success("Model trained!")

# Prediction example
st.dataframe(data)
