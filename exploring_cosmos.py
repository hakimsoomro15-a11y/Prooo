# =========================
# 0. IMPORTS
# exploring_cosmos.py
# Full application for "Exploring the Cosmos"

# =========================
# 1. IMPORTS
# =========================
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.preprocessing import LabelEncoder, StandardScaler
import plotly.express as px
import plotly.graph_objects as go
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, MaxPooling2D
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import seaborn as sns
import requests
from io import BytesIO
from PIL import Image
import os

# =========================
# 2. STREAMLIT PAGE CONFIG
# =========================
st.set_page_config(page_title="Exploring the Cosmos 🚀", layout="wide")

# Cosmic background style
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #0b0c10, #1f2833, #66fcf1, #45a29e);
    background-size: 400% 400%;
    animation: gradientBG 15s ease infinite;
    color: white;
}
@keyframes gradientBG {
    0%{background-position:0% 50%}
    50%{background-position:100% 50%}
    100%{background-position:0% 50%}
}
h1, h2, h3, h4, h5, h6 {
    color: #ffffff;
}
.stButton>button {
    background-color: #45a29e;
    color: white;
    border-radius: 12px;
    padding: 0.5em 1em;
}
</style>
""", unsafe_allow_html=True)

st.title("🌌 Exploring the Cosmos")

# =========================
# 3. LOAD OR CREATE DATASETS
# =========================

st.sidebar.header("Choose Module")
module = st.sidebar.selectbox("Select Module", ["Exoplanet Prediction", "Galaxy Classification", "Asteroid Analysis"])

# -------- Exoplanet dataset (Synthetic example or NASA Open Exoplanet Archive)
if module == "Exoplanet Prediction":
    st.header("Exoplanet Prediction")
    st.write("Predict if a planet is habitable based on features")

    # Load dataset (synthetic example)
    url = "https://raw.githubusercontent.com/owid/owid-datasets/master/datasets/Exoplanets/Exoplanets.csv"
    try:
        exo_df = pd.read_csv(url)
        exo_df = exo_df[['pl_name', 'pl_orbper', 'pl_rade', 'pl_bmasse', 'pl_eqt']].dropna()
        exo_df['habitable'] = np.where((exo_df['pl_rade']<2) & (exo_df['pl_eqt']<400), 1, 0)
    except:
        st.error("Failed to load exoplanet dataset.")
    
    st.write(exo_df.head())

    # Features & target
    X = exo_df[['pl_orbper', 'pl_rade', 'pl_bmasse', 'pl_eqt']]
    y = exo_df['habitable']

    # Train model
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    st.write("Accuracy:", round(accuracy_score(y_test, y_pred), 2))

    # Interactive prediction
    st.subheader("Predict Your Planet")
    pl_orbper = st.number_input("Orbital Period (days)", 0.1, 1000.0, 365.0)
    pl_rade = st.number_input("Planet Radius (Earth radii)", 0.1, 20.0, 1.0)
    pl_bmasse = st.number_input("Planet Mass (Earth masses)", 0.1, 100.0, 1.0)
    pl_eqt = st.number_input("Equilibrium Temperature (K)", 50, 1000, 288)

    if st.button("Predict Planet Habitability"):
        planet_features = np.array([[pl_orbper, pl_rade, pl_bmasse, pl_eqt]])
        prediction = clf.predict(planet_features)
        st.success("Habitable 🌱" if prediction[0]==1 else "Not Habitable ❌")

# -------- Galaxy Classification (using synthetic small dataset)
elif module == "Galaxy Classification":
    st.header("Galaxy Classification")
    st.write("Classify galaxies as Spiral or Elliptical")

    # For demonstration, let's download sample galaxy images
    os.makedirs("galaxy_images/train/spiral", exist_ok=True)
    os.makedirs("galaxy_images/train/elliptical", exist_ok=True)

    spiral_urls = [
        "https://upload.wikimedia.org/wikipedia/commons/3/30/NGC_1232_%28ESO%29.jpg"
    ]
    elliptical_urls = [
        "https://upload.wikimedia.org/wikipedia/commons/4/43/NGC_2768_-_HST.jpg"
    ]

    for i, url in enumerate(spiral_urls):
        response = requests.get(url)
        img = Image.open(BytesIO(response.content))
        img.save(f"galaxy_images/train/spiral/spiral{i}.jpg")
    for i, url in enumerate(elliptical_urls):
        response = requests.get(url)
        img = Image.open(BytesIO(response.content))
        img.save(f"galaxy_images/train/elliptical/elliptical{i}.jpg")

    # Image data generator
    datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
    train_gen = datagen.flow_from_directory(
        'galaxy_images/train',
        target_size=(64,64),
        batch_size=2,
        class_mode='categorical',
        subset='training'
    )
    val_gen = datagen.flow_from_directory(
        'galaxy_images/train',
        target_size=(64,64),
        batch_size=2,
        class_mode='categorical',
        subset='validation'
    )

    # Simple CNN model
    model = Sequential([
        Conv2D(16, (3,3), activation='relu', input_shape=(64,64,3)),
        MaxPooling2D(2,2),
        Conv2D(32, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Flatten(),
        Dense(32, activation='relu'),
        Dense(2, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(train_gen, validation_data=val_gen, epochs=1)  # 1 epoch for demo

    st.write("Model trained for Galaxy Classification (demo)")

    # Upload galaxy image for prediction
    uploaded_file = st.file_uploader("Upload a galaxy image")
    if uploaded_file:
        img = Image.open(uploaded_file).resize((64,64))
        img_array = np.expand_dims(np.array(img)/255.0, axis=0)
        prediction = model.predict(img_array)
        classes = list(train_gen.class_indices.keys())
        st.success(f"Predicted Galaxy Type: {classes[np.argmax(prediction)]}")

# -------- Asteroid Analysis (regression)
elif module == "Asteroid Analysis":
    st.header("Asteroid Analysis")
    st.write("Predict asteroid diameter based on orbital parameters")

    # Synthetic dataset
    np.random.seed(42)
    asteroid_df = pd.DataFrame({
        'orbital_period': np.random.uniform(200, 2000, 100),
        'semi_major_axis': np.random.uniform(1, 5, 100),
        'eccentricity': np.random.uniform(0, 0.3, 100),
        'diameter': np.random.uniform(0.5, 50, 100)
    })
    st.write(asteroid_df.head())

    # Train regression model
    X = asteroid_df[['orbital_period', 'semi_major_axis', 'eccentricity']]
    y = asteroid_df['diameter']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    reg = RandomForestRegressor(n_estimators=100, random_state=42)
    reg.fit(X_train, y_train)
    y_pred = reg.predict(X_test)
    st.write("RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 2))

    # Interactive prediction
    st.subheader("Predict Asteroid Diameter")
    orbital_period = st.number_input("Orbital Period (days)", 100, 5000, 1000)
    semi_major_axis = st.number_input("Semi-major Axis (AU)", 0.1, 10.0, 1.0)
    eccentricity = st.number_input("Eccentricity", 0.0, 1.0, 0.05)

    if st.button("Predict Diameter"):
        features = np.array([[orbital_period, semi_major_axis, eccentricity]])
        diameter = reg.predict(features)[0]
        st.success(f"Predicted Asteroid Diameter: {round(diameter,2)} km")
