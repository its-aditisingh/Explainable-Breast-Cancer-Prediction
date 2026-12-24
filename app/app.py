
import streamlit as st
import pandas as pd
import plotly.express as px

from pathlib import Path

from components.prediction import (
    load_metadata,
    load_models,
    predict_all_models
)

from components.explainability import (
    generate_shap_explanation
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Explainable Breast Cancer Prediction",
    page_icon="🩺",
    layout="wide"
)


# --------------------------------------------------
# LOAD MODEL ARTIFACTS
# --------------------------------------------------

@st.cache_resource
def initialize_models():

    metadata = load_metadata()
    models = load_models()

    return metadata, models


@st.cache_data
def load_background():

    base_dir = Path(__file__).resolve().parents[1]

    return pd.read_csv(
        base_dir / "models" / "shap_background.csv"
    )


metadata, models = initialize_models()

background_data = load_background()

feature_names = metadata["feature_names"]


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "Dashboard",
        "Prediction",
        "Model Comparison",
        "Explainable AI",
        "About Project"
    ]
)


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.title("Explainable Breast Cancer Prediction System")

    st.write(
        "A machine-learning research application "
        "for binary breast tumour classification "
        "with explainable AI."
    )

    st.info(
        "Research prototype only. This application "
        "is not intended for clinical diagnosis."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("ML Models", "3")
    col2.metric("Input Features", len(feature_names))
    col3.metric("XAI Framework", "SHAP")

    st.subheader("Selected Machine Learning Models")

    for model_name in models.keys():
        st.write(f"• {model_name}")


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

elif page == "Prediction":

    st.title("Breast Tumour Measurement Input")

    st.write(
        "Enter the 30 numerical measurements "
        "obtained through the appropriate diagnostic "
        "measurement process."
    )

    st.warning(
        "Do not enter guessed values or ordinary "
        "symptoms. Inputs must correspond to the "
        "WDBC feature definitions and units."
    )

    base_dir = Path(__file__).resolve().parents[1]

    raw_data = pd.read_csv(
        base_dir / "data" / "raw" /
        "breast_cancer_wdbc.csv"
    )

    target_columns = [
        col for col in raw_data.columns
        if col.strip().lower() == "diagnosis"
    ]

    id_columns = [
        col for col in raw_data.columns
        if col.strip().lower() == "id"
        or col.strip().lower().startswith("unnamed:")
    ]

    reference_data = raw_data.drop(
        columns=target_columns + id_columns,
        errors="ignore"
    )

    medians = reference_data[feature_names].median()

    st.subheader("Enter Measurement Values")

    feature_groups = {
        "Mean Measurements": [
            f for f in feature_names if f.endswith("1")
        ],
        "Standard Error Measurements": [
            f for f in feature_names if f.endswith("2")
        ],
        "Worst Measurements": [
            f for f in feature_names if f.endswith("3")
        ]
    }

    input_values = {}

    with st.form("prediction_form"):

        tabs = st.tabs(list(feature_groups.keys()))

        for tab, (group_name, features) in zip(
            tabs, feature_groups.items()
        ):

            with tab:

                st.subheader(group_name)

                for feature in features:

                    input_values[feature] = st.number_input(
                        feature,
                        value=float(medians[feature]),
                        format="%.4f",
                        key=f"input_{feature}"
                    )

        submitted = st.form_submit_button(
            "Generate Predictions",
            type="primary",
            use_container_width=True
        )

    if submitted:

        if set(input_values.keys()) != set(feature_names):
            st.error(
                "Input feature configuration is incomplete."
            )

        else:

            st.session_state["input_data"] = input_values

            results = predict_all_models(
                input_values,
                models,
                metadata
            )

            st.session_state["prediction_results"] = results

            st.success("Predictions generated successfully.")

            st.subheader("Prediction Results")

            display_results = results.copy()

            display_results[
                "Benign Probability"
            ] = (
                display_results["Benign Probability"] * 100
            ).round(2).astype(str) + "%"

            display_results[
                "Malignant Probability"
            ] = (
                display_results["Malignant Probability"] * 100
            ).round(2).astype(str) + "%"

            st.dataframe(
                display_results,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Probabilities are model outputs, not "
                "calibrated clinical risk estimates."
            )


# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------

elif page == "Model Comparison":

    st.title("Machine Learning Model Comparison")

    if "prediction_results" not in st.session_state:

        st.info(
            "Generate a prediction first to compare "
            "the three models on the same observation."
        )

    else:

        results = st.session_state["prediction_results"]

        fig = px.bar(
            results,
            x="Model",
            y="Malignant Probability",
            color="Model",
            title="Malignant-Class Probability Comparison",
            text_auto=".3f"
        )

        fig.update_layout(
            yaxis_title="Predicted Probability",
            xaxis_title="Machine Learning Model",
            yaxis_range=[0, 1]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True
        )


# --------------------------------------------------
# EXPLAINABLE AI
# --------------------------------------------------

elif page == "Explainable AI":

    st.title("Explainable Artificial Intelligence")

    st.write(
        "Understand how individual input measurements "
        "contribute to a selected model's malignant-class "
        "probability."
    )

    if "input_data" not in st.session_state:

        st.info(
            "Generate a prediction first to view "
            "individual SHAP explanations."
        )

    else:

        selected_model = st.selectbox(
            "Select Model",
            list(models.keys())
        )

        if st.button(
            "Generate SHAP Explanation",
            type="primary"
        ):

            with st.spinner(
                "Calculating SHAP feature contributions..."
            ):

                explanation_df = generate_shap_explanation(
                    model=models[selected_model],
                    background_data=background_data,
                    input_data=st.session_state["input_data"],
                    feature_names=feature_names
                )

                st.session_state["explanation_df"] = (
                    explanation_df
                )

                st.session_state["explanation_model"] = (
                    selected_model
                )

        if (
            "explanation_df" in st.session_state
            and st.session_state.get("explanation_model")
            == selected_model
        ):

            explanation_df = st.session_state[
                "explanation_df"
            ]

            st.subheader(
                f"Feature Contributions: {selected_model}"
            )

            top_features = explanation_df.head(15).copy()

            fig = px.bar(
                top_features.sort_values("SHAP Value"),
                x="SHAP Value",
                y="Feature",
                orientation="h",
                color="SHAP Value",
                color_continuous_scale="RdBu",
                title="Individual SHAP Feature Contributions"
            )

            fig.add_vline(
                x=0,
                line_dash="dash"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "Positive contributions increase the model's "
                "malignant-class probability; negative "
                "contributions decrease it."
            )

            st.dataframe(
                explanation_df,
                use_container_width=True,
                hide_index=True
            )


# --------------------------------------------------
# ABOUT PROJECT
# --------------------------------------------------

elif page == "About Project":

    st.title("About the Project")

    st.markdown(
        """
        ### Explainable Breast Cancer Prediction System

        **Dataset:** Wisconsin Diagnostic Breast Cancer

        **Classification:** Benign vs Malignant

        **Machine Learning Models:**
        - Logistic Regression
        - Support Vector Machine
        - HistGradientBoosting

        **Explainability:** SHAP

        **Application Framework:** Streamlit

        ### Research Objective

        To investigate machine-learning-based breast
        tumour classification and improve the transparency
        of model predictions through explainable AI.
        """
    )

    st.warning(
        "This is an experimental research application. "
        "It has not been validated for clinical use and "
        "must not be used to make medical decisions."
    )
