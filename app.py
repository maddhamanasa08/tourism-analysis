

import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="Tourism Experience Analytics",
    page_icon="🌍",
    layout="wide"
)

st.title("🌍 Tourism Experience Analytics")
st.write(
    "Explore tourism trends, predict visitor preferences "
    "and discover personalized attraction recommendations."
)

# Load models and data
rating_model = joblib.load("rating_model.pkl")
mode_model = joblib.load("visit_mode_model.pkl")

recommendation_package = joblib.load(
    "recommendation_system.pkl"
)

user_item = recommendation_package["user_item_matrix"]
similarity = recommendation_package["item_similarity_df"]
catalog = recommendation_package["catalog"]

data = pd.read_csv("tourism_merged.csv")

# Dashboard
st.header("Tourism Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Visits", len(data))

col2.metric(
    "Total Attractions",
    data["Attraction"].nunique()
)

col3.metric(
    "Average Rating",
    round(data["Rating"].mean(), 2)
)

st.subheader("Top 10 Attractions")

top_attractions = (
    data["Attraction"]
    .value_counts()
    .head(10)
)

st.bar_chart(top_attractions)

st.subheader("Visit Mode Distribution")

mode_counts = data["VisitModeName"].value_counts()

st.bar_chart(mode_counts)

# Prediction inputs
st.header("Predict Your Visit Mode and Attraction Rating")

def options_for(column):
    return sorted(
        data[column].dropna().astype(str).unique().tolist()
    )

with st.form("prediction_form"):

    continent = st.selectbox(
        "Continent",
        options_for("UserContinentName")
    )

    region = st.selectbox(
        "Region",
        options_for("UserRegionName")
    )

    country = st.selectbox(
        "Country",
        options_for("UserCountryName")
    )

    user_city = st.selectbox(
        "Your City",
        options_for("UserCityName")
    )

    attraction_city = st.selectbox(
        "Attraction City",
        options_for("AttractionCityName")
    )

    attraction_type = st.selectbox(
        "Attraction Type",
        options_for("AttractionTypeName")
    )

    visit_year = st.number_input(
        "Visit Year",
        min_value=2013,
        max_value=2035,
        value=2026
    )

    visit_month = st.selectbox(
        "Visit Month",
        list(range(1, 13))
    )

    submitted = st.form_submit_button(
        "Predict Visit Mode and Rating"
    )

if submitted:

    class_input = pd.DataFrame([{
        "UserContinentName": continent,
        "UserRegionName": region,
        "UserCountryName": country,
        "UserCityName": user_city,
        "AttractionCityName": attraction_city,
        "AttractionTypeName": attraction_type,
        "VisitYear": visit_year,
        "VisitMonth": visit_month
    }])

    predicted_mode = mode_model.predict(
        class_input
    )[0]

    st.success(
        f"Predicted Visit Mode: {predicted_mode}"
    )

    reg_input = class_input.copy()
    reg_input["VisitModeName"] = predicted_mode

    predicted_rating = rating_model.predict(
        reg_input
    )[0]

    predicted_rating = np.clip(
        predicted_rating, 1, 5
    )

    st.success(
        f"Predicted Attraction Rating: {predicted_rating:.2f} / 5"
    )

# Recommendation section
st.header("Personalized Attraction Recommendations")

user_id = st.number_input(
    "Enter an existing User ID",
    min_value=0,
    step=1
)

if st.button("Recommend Attractions"):

    if user_id in user_item.index:

        user_ratings = user_item.loc[user_id]

        scores = pd.Series(
            similarity.values @ user_ratings.values,
            index=similarity.index
        )

        visited = user_ratings[
            user_ratings > 0
        ].index

        scores.loc[visited] = -1

        recommended_ids = (
            scores.sort_values(ascending=False)
            .head(10)
            .index
        )

        recommendations = catalog[
            catalog["AttractionId"].isin(recommended_ids)
        ].copy()

        recommendations["Score"] = (
            recommendations["AttractionId"].map(scores)
        )

        recommendations = recommendations.sort_values(
            "Score", ascending=False
        )

    else:

        recommendations = catalog.sort_values(
            "Visit_Count",
            ascending=False
        ).head(10)

        st.info(
            "User not found. Showing popular attractions instead."
        )

    display_columns = [
        c for c in [
            "Attraction",
            "AttractionType",
            "CityName",
            "AttractionAddress",
            "Average_Rating",
            "Visit_Count"
        ]
        if c in recommendations.columns
    ]

    st.dataframe(
        recommendations[display_columns],
        use_container_width=True
    )

st.caption(
    "Tourism Experience Analytics – Classification, "
    "Prediction and Recommendation System"
)
