"""LIME and SHAP helpers. Both must explain the SAME model output (minutes)
and map back to the original input features.

Fill in following Chapter 19 (LIME) and Chapter 20 (SHAP) of the course notes.
"""


def lime_explain(model_predict_fn, x_row, training_data, feature_names, seed: int = 0):
    """Return: feature weights, LIME weighted R^2 (fidelity),
    local-surrogate prediction, and black-box prediction at x_row."""
    raise NotImplementedError


def shap_explain(explainer, x_row, feature_names):
    """Return: SHAP values, baseline (expected value), reconstructed output
    (baseline + sum of SHAP values), and absolute reconstruction error."""
    raise NotImplementedError


def top3_agreement(lime_weights, shap_values) -> float:
    """Rank by absolute importance; count overlap of top-3 lists; divide by 3."""
    raise NotImplementedError


def directional_agreement(lime_weights, shap_values, shared_features) -> float:
    """Share of shared top-3 features whose sign agrees between LIME and SHAP."""
    raise NotImplementedError
