
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 House Price Prediction System")
st.markdown(
    "Predict house prices using Machine Learning "
    "with a Random Forest Regression model."
)

# ---------------------------------
# LOAD DATASET
# ---------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("Housing.csv")

try:
    df = load_data()
except FileNotFoundError:
    st.error("Housing.csv not found. Keep it in the same folder as app.py.")
    st.stop()

if "price" not in df.columns:
    st.error("Dataset must contain a 'price' column.")
    st.stop()

df = df.dropna(subset=["price"]).copy()

# ---------------------------------
# DATASET INFORMATION
# ---------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Home",
        "Dataset",
        "Price Prediction",
        "Model Performance"
    ]
)

if page == "Home":

    st.subheader("Welcome to House Price Prediction")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Houses", len(df))
    col2.metric("Average Price", f"{df['price'].mean():,.0f}")
    col3.metric("Average Area", f"{df['area'].mean():,.0f}")

    st.subheader("About the Project")

    st.write("""
    This application predicts house prices based on property
    characteristics.

    Machine learning algorithm:
    - Random Forest Regression

    Input features include:
    - Area
    - Bedrooms
    - Bathrooms
    - Stories
    - Main road
    - Guest room
    - Basement
    - Hot water heating
    - Air conditioning
    - Parking
    - Preferred area
    - Furnishing status
    """)

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)


elif page == "Dataset":

    st.subheader("Housing Dataset")

    st.write("Dataset Shape:", df.shape)

    st.write("Dataset Information")
    st.dataframe(df.describe(), use_container_width=True)

    st.write("Complete Dataset")
    st.dataframe(df, use_container_width=True)

    st.subheader("Missing Values")
    st.dataframe(df.isnull().sum())

    st.subheader("Price Distribution")
    st.bar_chart(df["price"])


# ---------------------------------
# MODEL TRAINING
# ---------------------------------

@st.cache_resource
def train_model(csv_data):

    from io import BytesIO

    data = pd.read_csv(BytesIO(csv_data))

    data = data.dropna(subset=["price"]).copy()

    X = data.drop(columns=["price"])
    y = pd.to_numeric(data["price"], errors="coerce")

    valid = y.notna()
    X = X.loc[valid]
    y = y.loc[valid]

    numerical_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessing = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("regressor", RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            min_samples_leaf=2
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    return model, mae, rmse, r2, X, numerical_features, categorical_features


model, mae, rmse, r2, X, numerical_features, categorical_features = train_model(
    df.to_csv(index=False).encode("utf-8")
)


# ---------------------------------
# PRICE PREDICTION PAGE
# ---------------------------------

if page == "Price Prediction":

    st.subheader("Enter House Details")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            area = st.number_input(
                "Area (sq. ft.)",
                min_value=1,
                value=5000
            )

            bedrooms = st.number_input(
                "Number of Bedrooms",
                min_value=1,
                max_value=20,
                value=3
            )

            bathrooms = st.number_input(
                "Number of Bathrooms",
                min_value=1,
                max_value=10,
                value=2
            )

            stories = st.number_input(
                "Number of Stories",
                min_value=1,
                max_value=10,
                value=2
            )

            parking = st.number_input(
                "Parking Spaces",
                min_value=0,
                max_value=10,
                value=1
            )

            mainroad = st.selectbox(
                "Main Road",
                ["yes", "no"]
            )

            guestroom = st.selectbox(
                "Guest Room",
                ["yes", "no"]
            )

        with col2:

            basement = st.selectbox(
                "Basement",
                ["yes", "no"]
            )

            hotwaterheating = st.selectbox(
                "Hot Water Heating",
                ["yes", "no"]
            )

            airconditioning = st.selectbox(
                "Air Conditioning",
                ["yes", "no"]
            )

            prefarea = st.selectbox(
                "Preferred Area",
                ["yes", "no"]
            )

            furnishingstatus = st.selectbox(
                "Furnishing Status",
                ["furnished", "semi-furnished", "unfurnished"]
            )

        submit = st.form_submit_button(
            "Predict House Price",
            type="primary",
            use_container_width=True
        )

    if submit:

        input_data = pd.DataFrame([{
            "area": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "stories": stories,
            "mainroad": mainroad,
            "guestroom": guestroom,
            "basement": basement,
            "hotwaterheating": hotwaterheating,
            "airconditioning": airconditioning,
            "parking": parking,
            "prefarea": prefarea,
            "furnishingstatus": furnishingstatus
        }])

        # Match the training feature order
        input_data = input_data[X.columns]

        prediction = model.predict(input_data)[0]

        st.success("Prediction Completed Successfully!")

        st.metric(
            "Predicted House Price",
            f"{prediction:,.0f}"
        )

        st.info(
            "This is an estimated price generated by "
            "the machine learning model."
        )


# ---------------------------------
# MODEL PERFORMANCE PAGE
# ---------------------------------

elif page == "Model Performance":

    st.subheader("Machine Learning Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("R² Score", f"{r2:.4f}")
    col2.metric("Mean Absolute Error", f"{mae:,.2f}")
    col3.metric("Root Mean Squared Error", f"{rmse:,.2f}")

    st.write("### Model Evaluation")

    st.write(
        "**R² Score:** Measures how well the model "
        "explains price variations."
    )

    st.write(
        "**MAE:** Measures the average absolute prediction error."
    )

    st.write(
        "**RMSE:** Measures prediction error while "
        "penalizing larger errors."
    )

    st.write("### Feature Importance")

    preprocessing = model.named_steps["preprocessing"]
    regressor = model.named_steps["regressor"]

    feature_names = preprocessing.get_feature_names_out()

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": regressor.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    ).head(15)

    st.bar_chart(
        importance_df.set_index("Feature")
    )

# ---------------------------------
# FOOTER
# ---------------------------------

st.divider()

st.caption(
    "House Price Prediction System | "
    "Python | Streamlit | Scikit-learn"
)
