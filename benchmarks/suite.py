"""The benchmark suite: which datasets and model families the summaries report.

One definition shared by every summariser, so a change of suite cannot reach
some tables and miss others.

`ct_slices` is excluded from `SUITE`. Its rows are grouped by patient, and a
random split over slices leaks a patient across the train/test boundary, so it
is reported separately as a grouped-split case study and feeds no aggregate.
"""

SUITE = [
    "california_housing",
    "concrete",
    "diabetes",
    "energy",
    "kin8nm",
    "naval",
    "power_plant",
    "protein",
    "wine",
    "yacht",
]

CASE_STUDY_DATASET = "ct_slices"

PUBLISHED = "treeffuser_published"
SCORE_FLEX_SDE = "treeffuser_score_flex_sde"
FM = "treeffuser_fm"

HEADLINE_SPACES = [PUBLISHED, SCORE_FLEX_SDE, FM]

COMPETITOR_SPACES = [
    "qreg_lightgbm",
    "quantile_forest",
    "catboost_uncertainty",
    "ngboost",
    "deep_ensemble",
    "ibug",
    "card",
]

# Families carrying a displayed row. The frozen score+ and PF-ODE arms are
# appendix-only and stay out of the aggregates.
SPACES = HEADLINE_SPACES + COMPETITOR_SPACES

DISPLAY = {
    PUBLISHED: "Treeffuser (published)",
    SCORE_FLEX_SDE: "DiffGBM (score-flex)",
    FM: "DiffGBM-FM",
    "treeffuser_score_plus": "DiffGBM-score+",
    "treeffuser_score_flex": "DiffGBM-score-flex-ODE",
    "qreg_lightgbm": "QReg-LightGBM",
    "quantile_forest": "QRF",
    "catboost_uncertainty": "CatBoost-unc.",
    "ngboost": "NGBoost",
    "deep_ensemble": "Deep ensemble",
    "ibug": "iBUG",
    "card": "CARD-style diffusion",
}


def label(space: str) -> str:
    """Display name for a search-space id, falling back to the id itself."""
    return DISPLAY.get(space, space)
