
import shap
import pandas as pd


def generate_shap_explanation(
    model,
    background_data,
    input_data,
    feature_names
):

    background_df = pd.DataFrame(
        background_data,
        columns=feature_names
    )

    input_df = pd.DataFrame(
        [input_data],
        columns=feature_names
    )

    explainer = shap.Explainer(
        model.predict_proba,
        background_df,
        algorithm="permutation",
        feature_names=feature_names,
        output_names=["Benign", "Malignant"]
    )

    explanation = explainer(
        input_df,
        max_evals=2 * len(feature_names) + 1
    )

    malignant_values = explanation.values[0, :, 1]

    result = pd.DataFrame({
        "Feature": feature_names,
        "SHAP Value": malignant_values
    })

    result["Absolute SHAP"] = result["SHAP Value"].abs()

    result = result.sort_values(
        by="Absolute SHAP",
        ascending=False
    )

    return result
