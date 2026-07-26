from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "processed_data"
OUTPUT_DIR = PROJECT_DIR / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
FINAL_TABLE_DIR = OUTPUT_DIR / "final_tables"
FINAL_FIGURE_DIR = OUTPUT_DIR / "final_figures"

FINAL_TABLE_DIR.mkdir(parents=True, exist_ok=True)
FINAL_FIGURE_DIR.mkdir(parents=True, exist_ok=True)


ANNUAL_DATA = (
    PROCESSED_DIR
    / "master_panel_annual_stable_2015_2023.csv"
)

CURRENT_DATA = (
    PROCESSED_DIR
    / "current_validation_stable_2015_2025.csv"
)


INPUT_TABLES = {
    "descriptives":
        TABLE_DIR / "table_descriptive_statistics.csv",
    "baseline_key":
        TABLE_DIR / "table_key_baseline_coefficients.csv",
    "portfolio_key":
        TABLE_DIR
        / "table_portfolio_robustness_key_results.csv",
    "within_vif":
        TABLE_DIR / "table_within_vif.csv",
    "temporal":
        TABLE_DIR
        / "table_temporal_falsification_key_results.csv",
    "temporal_corrected":
        TABLE_DIR
        / "table_temporal_falsification_corrected.csv",
    "current_validation":
        TABLE_DIR
        / "table_current_validation_key_results.csv",
    "culture":
        TABLE_DIR
        / "table_culture_moderation_key_results.csv",
    "culture_multiple":
        TABLE_DIR
        / "table_culture_multiple_testing.csv",
    "reciprocal":
        TABLE_DIR
        / "table_reciprocal_dynamics_key_results.csv",
}


TARGET = "economic_technology_portfolio_stable"


def section(title: str) -> None:
    print("\n" + "=" * 110)
    print(title)
    print("=" * 110)


def read_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Gerekli dosya bulunamadı: {path}"
        )

    return pd.read_csv(path)


def significance_symbol(p_value: float) -> str:
    if pd.isna(p_value):
        return ""

    if p_value < 0.01:
        return "***"

    if p_value < 0.05:
        return "**"

    if p_value < 0.10:
        return "*"

    return ""


def format_estimate(
    coefficient: float,
    std_error: float,
    p_value: float,
) -> str:
    return (
        f"{coefficient:.4f}"
        f"{significance_symbol(p_value)}"
        f"\n({std_error:.4f})"
    )


def save_figure(
    figure: plt.Figure,
    filename: str,
) -> None:
    png_path = FINAL_FIGURE_DIR / f"{filename}.png"
    pdf_path = FINAL_FIGURE_DIR / f"{filename}.pdf"

    figure.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
    )

    figure.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    plt.close(figure)


def build_table1_descriptives(
    descriptives: pd.DataFrame,
) -> pd.DataFrame:
    section("TABLE 1 — DESCRIPTIVE STATISTICS")

    variable_labels = {
        "happiness": "Life satisfaction",
        "sdg_index_stable":
            "Reconstructed SDG index",
        "sdg_balance_cv_stable":
            "SDG portfolio balance",
        "human_wellbeing_portfolio_stable":
            "Human well-being portfolio",
        "economic_technology_portfolio_stable":
            "Productive capacity portfolio",
        "ecological_portfolio_stable":
            "Ecological portfolio",
        "institutional_social_portfolio_stable":
            "Institutional–social portfolio",
        "log_gdp_whr":
            "Log GDP per capita",
        "social_support":
            "Social support",
        "healthy_life_expectancy":
            "Healthy life expectancy",
        "freedom":
            "Freedom to make life choices",
        "generosity":
            "Generosity",
        "corruption_perception":
            "Perceived corruption",
    }

    selected = descriptives[
        descriptives["variable"].isin(
            variable_labels.keys()
        )
    ].copy()

    selected["Variable"] = selected[
        "variable"
    ].map(variable_labels)

    table = selected[
        [
            "Variable",
            "observations",
            "mean",
            "std_dev",
            "minimum",
            "median",
            "maximum",
        ]
    ].copy()

    table.columns = [
        "Variable",
        "N",
        "Mean",
        "SD",
        "Minimum",
        "Median",
        "Maximum",
    ]

    numeric_columns = [
        "Mean",
        "SD",
        "Minimum",
        "Median",
        "Maximum",
    ]

    table[numeric_columns] = table[
        numeric_columns
    ].round(3)

    table.to_csv(
        FINAL_TABLE_DIR
        / "Table_1_Descriptive_Statistics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(table.to_string(index=False))

    return table


def extract_model_row(
    df: pd.DataFrame,
    model: str,
    variable: str,
    covariance: str | None = None,
) -> pd.Series | None:
    sample = df[
        (df["model"] == model)
        & (df["variable"] == variable)
    ].copy()

    if covariance is not None and "covariance" in sample.columns:
        sample = sample[
            sample["covariance"] == covariance
        ]

    if sample.empty:
        return None

    return sample.iloc[0]


def build_table2_main_results(
    portfolio: pd.DataFrame,
    baseline: pd.DataFrame,
) -> pd.DataFrame:
    section("TABLE 2 — MAIN RESULTS")

    specifications = [
        (
            "Productive capacity, no controls",
            portfolio,
            "A1_EconTech_NoControls",
            TARGET,
            "entity_clustered",
        ),
        (
            "Productive capacity, GDP control",
            portfolio,
            "A2_EconTech_Macro",
            TARGET,
            "entity_clustered",
        ),
        (
            "Productive capacity, core controls",
            portfolio,
            "A3_EconTech_Core",
            TARGET,
            "entity_clustered",
        ),
        (
            "Productive capacity, extended controls",
            portfolio,
            "A4_EconTech_Extended",
            TARGET,
            "entity_clustered",
        ),
        (
            "All SDG portfolios jointly",
            portfolio,
            "B2_All_Portfolios",
            TARGET,
            "entity_clustered",
        ),
        (
            "Total reconstructed SDG index",
            baseline,
            "M3_Stable_SDG",
            "sdg_index_stable",
            "clustered",
        ),
    ]

    rows = []

    for (
        label,
        source,
        model,
        variable,
        covariance,
    ) in specifications:
        row = extract_model_row(
            source,
            model,
            variable,
            covariance,
        )

        if row is None:
            continue

        rows.append(
            {
                "Specification": label,
                "Coefficient": row["coefficient"],
                "Standard error": row["std_error"],
                "p-value": row["p_value"],
                "Formatted estimate": format_estimate(
                    row["coefficient"],
                    row["std_error"],
                    row["p_value"],
                ),
                "Observations": int(row["observations"]),
                "Countries": int(row["entities"]),
                "Within R²": row["within_r2"],
            }
        )

    table = pd.DataFrame(rows)

    table.to_csv(
        FINAL_TABLE_DIR
        / "Table_2_Main_TWFE_Results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(
        table[
            [
                "Specification",
                "Formatted estimate",
                "Observations",
                "Countries",
                "Within R²",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    return table


def build_table3_decomposition(
    portfolio: pd.DataFrame,
    vif: pd.DataFrame,
) -> pd.DataFrame:
    section("TABLE 3 — PORTFOLIO DECOMPOSITION")

    specifications = [
        (
            "SDG 7",
            "C1_Separate_goal7",
            "goal7_score_stable",
        ),
        (
            "SDG 8",
            "C1_Separate_goal8",
            "goal8_score_stable",
        ),
        (
            "SDG 9",
            "C1_Separate_goal9",
            "goal9_score_stable",
        ),
        (
            "Excluding SDG 7",
            "D1_Exclude_Goal7",
            "d1_exclude_goal7_portfolio",
        ),
        (
            "Excluding SDG 8",
            "D2_Exclude_Goal8",
            "d2_exclude_goal8_portfolio",
        ),
        (
            "Excluding SDG 9",
            "D3_Exclude_Goal9",
            "d3_exclude_goal9_portfolio",
        ),
        (
            "Standardized productive capacity portfolio",
            "E1_Standardized_Portfolios",
            (
                "economic_technology_portfolio_"
                "stable_within_z"
            ),
        ),
    ]

    rows = []

    for label, model, variable in specifications:
        row = extract_model_row(
            portfolio,
            model,
            variable,
            "entity_clustered",
        )

        if row is None:
            continue

        rows.append(
            {
                "Specification": label,
                "Coefficient": row["coefficient"],
                "Standard error": row["std_error"],
                "p-value": row["p_value"],
                "Formatted estimate": format_estimate(
                    row["coefficient"],
                    row["std_error"],
                    row["p_value"],
                ),
                "Observations": int(row["observations"]),
                "Countries": int(row["entities"]),
            }
        )

    table = pd.DataFrame(rows)

    max_vif = pd.to_numeric(
        vif["within_vif"],
        errors="coerce",
    ).max()

    table["Maximum within-VIF"] = max_vif

    table.to_csv(
        FINAL_TABLE_DIR
        / "Table_3_Portfolio_Decomposition.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(table.to_string(index=False))

    return table


def build_table4_temporal(
    temporal: pd.DataFrame,
    corrected: pd.DataFrame,
) -> pd.DataFrame:
    section("TABLE 4 — TEMPORAL AND FALSIFICATION TESTS")

    temporal_specs = [
        (
            "Contemporaneous",
            "T1_Contemporaneous",
            TARGET,
        ),
        (
            "One-year lag",
            "T2_Lag1",
            f"{TARGET}_lag1",
        ),
        (
            "Two-year lag",
            "T3_Lag2",
            f"{TARGET}_lag2",
        ),
        (
            "One-year lead placebo",
            "T5_Lead1_Placebo",
            f"{TARGET}_lead1",
        ),
        (
            "Lagged happiness controlled",
            "T8_Lagged_Happiness",
            TARGET,
        ),
        (
            "Excluding 2020–2021",
            "T9_Exclude_2020_2021",
            TARGET,
        ),
        (
            "Balanced panel",
            "T12_Balanced_Panel",
            TARGET,
        ),
    ]

    rows = []

    for label, model, variable in temporal_specs:
        row = extract_model_row(
            temporal,
            model,
            variable,
        )

        if row is None:
            continue

        rows.append(
            {
                "Test": label,
                "Coefficient": row["coefficient"],
                "Standard error": row["std_error"],
                "p-value": row["p_value"],
                "Formatted estimate": format_estimate(
                    row["coefficient"],
                    row["std_error"],
                    row["p_value"],
                ),
                "Observations": int(row["observations"]),
                "Countries": int(row["entities"]),
            }
        )

    corrected_specs = [
        (
            "First difference",
            "F1_First_Difference",
            f"delta_{TARGET}",
        ),
        (
            "Country-specific trends",
            "F2_Country_Specific_Trends",
            TARGET,
        ),
        (
            "Reverse direction",
            "F3_Reverse_Direction",
            "happiness_lag1",
        ),
        (
            "Two-year lead, distributed model",
            "F4_Distributed_Lead_Lag",
            f"{TARGET}_lead2",
        ),
    ]

    for label, model, variable in corrected_specs:
        row = extract_model_row(
            corrected,
            model,
            variable,
        )

        if row is None:
            continue

        rows.append(
            {
                "Test": label,
                "Coefficient": row["coefficient"],
                "Standard error": row["std_error"],
                "p-value": row["p_value"],
                "Formatted estimate": format_estimate(
                    row["coefficient"],
                    row["std_error"],
                    row["p_value"],
                ),
                "Observations": int(row["observations"]),
                "Countries": int(row["entities"]),
            }
        )

    table = pd.DataFrame(rows)

    table.to_csv(
        FINAL_TABLE_DIR
        / "Table_4_Temporal_Falsification.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(table.to_string(index=False))

    return table


def build_table5_validation(
    validation: pd.DataFrame,
) -> pd.DataFrame:
    section("TABLE 5 — CURRENT VALIDATION")

    selected_models = [
        "V1_EconTech",
        "V2_Total_SDG",
        "V3_EconTech_and_Total",
        "V4_Nonoverlapping_Windows",
        "V5_Cross_Section_2025",
        "V6_Goals_7_8_9",
        "V7_EconTech_and_Balance",
    ]

    selected_variables = [
        TARGET,
        "sdg_index_stable",
        "goal7_score_stable",
        "goal8_score_stable",
        "goal9_score_stable",
        "sdg_balance_cv_stable",
    ]

    table = validation[
        validation["model"].isin(selected_models)
        & validation["variable"].isin(selected_variables)
    ].copy()

    table["Formatted estimate"] = table.apply(
        lambda row: format_estimate(
            row["coefficient"],
            row["std_error"],
            row["p_value"],
        ),
        axis=1,
    )

    table = table[
        [
            "model",
            "variable",
            "Formatted estimate",
            "p_value",
            "observations",
            "entities",
            "within_r2",
            "estimator",
        ]
    ]

    table.columns = [
        "Model",
        "Variable",
        "Formatted estimate",
        "p-value",
        "Observations",
        "Countries",
        "R²",
        "Estimator",
    ]

    table.to_csv(
        FINAL_TABLE_DIR
        / "Table_5_Current_Validation.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(table.round(4).to_string(index=False))

    return table


def build_table6_culture(
    culture: pd.DataFrame,
    culture_multiple: pd.DataFrame,
) -> pd.DataFrame:
    section("TABLE 6 — CULTURAL MODERATION")

    separate = culture[
        culture["analysis"]
        == "Separate interaction"
    ].copy()

    adjustment_columns = [
        "culture_variable",
        "p_value_fdr",
        "p_value_holm",
    ]

    adjustment = culture_multiple[
        adjustment_columns
    ].copy()

    separate["culture_variable"] = (
        separate["variable"]
        .str.extract(r"_x_([A-Z0-9]+)_z")
    )

    table = separate.merge(
        adjustment,
        on="culture_variable",
        how="left",
    )

    table["Formatted estimate"] = table.apply(
        lambda row: format_estimate(
            row["coefficient"],
            row["std_error"],
            row["p_value"],
        ),
        axis=1,
    )

    table = table[
        [
            "culture_variable",
            "Formatted estimate",
            "p_value",
            "p_value_fdr",
            "p_value_holm",
            "observations",
            "entities",
        ]
    ]

    table.columns = [
        "Culture dimension",
        "Interaction estimate",
        "Raw p-value",
        "FDR p-value",
        "Holm p-value",
        "Observations",
        "Countries",
    ]

    table.to_csv(
        FINAL_TABLE_DIR
        / "Table_6_Cultural_Moderation.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(table.round(4).to_string(index=False))

    return table


def build_table7_reciprocal(
    reciprocal: pd.DataFrame,
) -> pd.DataFrame:
    section("TABLE 7 — RECIPROCAL DYNAMICS")

    selected_models = [
        "R1_EconTech_to_Happiness",
        "R2_Happiness_to_EconTech",
        "R3_Two_Lag_Happiness",
        "R4_Two_Lag_EconTech",
        "R5_Balanced_EconTech_to_Happiness",
        "R6_Balanced_Happiness_to_EconTech",
        "R7_Standardized_EconTech_to_Happiness",
        "R8_Standardized_Happiness_to_EconTech",
    ]

    table = reciprocal[
        reciprocal["model"].isin(selected_models)
    ].copy()

    table["Formatted estimate"] = table.apply(
        lambda row: format_estimate(
            row["coefficient"],
            row["std_error"],
            row["p_value"],
        ),
        axis=1,
    )

    table = table[
        [
            "model",
            "dependent",
            "variable",
            "Formatted estimate",
            "p_value",
            "observations",
            "entities",
            "within_r2",
        ]
    ]

    table.columns = [
        "Model",
        "Dependent variable",
        "Predictor",
        "Formatted estimate",
        "p-value",
        "Observations",
        "Countries",
        "Within R²",
    ]

    table.to_csv(
        FINAL_TABLE_DIR
        / "Table_7_Reciprocal_Dynamics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(table.round(4).to_string(index=False))

    return table


def two_way_demean(
    df: pd.DataFrame,
    variable: str,
) -> pd.Series:
    country_mean = (
        df.groupby("iso3c")[variable]
        .transform("mean")
    )

    year_mean = (
        df.groupby("year")[variable]
        .transform("mean")
    )

    overall_mean = df[variable].mean()

    return (
        df[variable]
        - country_mean
        - year_mean
        + overall_mean
    )


def figure1_annual_trends(
    annual: pd.DataFrame,
) -> None:
    section("FIGURE 1 — ANNUAL TRENDS")

    annual_means = (
        annual.groupby("year")
        .agg(
            happiness=("happiness", "mean"),
            sdg=("sdg_index_stable", "mean"),
            econtech=(TARGET, "mean"),
        )
        .reset_index()
    )

    for variable in [
        "happiness",
        "sdg",
        "econtech",
    ]:
        mean_value = annual_means[
            variable
        ].mean()

        std_value = annual_means[
            variable
        ].std(ddof=1)

        annual_means[
            f"{variable}_z"
        ] = (
            annual_means[variable]
            - mean_value
        ) / std_value

    fig, ax = plt.subplots(figsize=(9, 5.5))

    ax.plot(
        annual_means["year"],
        annual_means["happiness_z"],
        marker="o",
        label="Life satisfaction",
    )

    ax.plot(
        annual_means["year"],
        annual_means["sdg_z"],
        marker="s",
        label="Total SDG index",
    )

    ax.plot(
        annual_means["year"],
        annual_means["econtech_z"],
        marker="^",
        label="Productive capacity portfolio",
    )

    ax.axhline(
        0,
        linewidth=0.8,
    )

    ax.set_xlabel("Year")
    ax.set_ylabel("Standardized annual mean")
    ax.set_title(
        "Annual evolution of happiness and SDG performance"
    )
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)

    save_figure(
        fig,
        "Figure_1_Annual_Trends",
    )


def figure2_within_relationship(
    annual: pd.DataFrame,
) -> None:
    section("FIGURE 2 — WITHIN RELATIONSHIP")

    sample = annual[
        [
            "iso3c",
            "year",
            "happiness",
            TARGET,
        ]
    ].dropna().copy()

    sample["happiness_within"] = (
        two_way_demean(
            sample,
            "happiness",
        )
    )

    sample["econtech_within"] = (
        two_way_demean(
            sample,
            TARGET,
        )
    )

    slope, intercept = np.polyfit(
        sample["econtech_within"],
        sample["happiness_within"],
        1,
    )

    x_values = np.linspace(
        sample["econtech_within"].min(),
        sample["econtech_within"].max(),
        200,
    )

    y_values = (
        intercept + slope * x_values
    )

    fig, ax = plt.subplots(figsize=(8.5, 5.5))

    ax.scatter(
        sample["econtech_within"],
        sample["happiness_within"],
        alpha=0.35,
        s=18,
    )

    ax.plot(
        x_values,
        y_values,
        linewidth=2,
    )

    ax.axhline(
        0,
        linewidth=0.8,
    )

    ax.axvline(
        0,
        linewidth=0.8,
    )

    ax.set_xlabel(
        "Productive capacity portfolio\n"
        "(country- and year-demeaned)"
    )

    ax.set_ylabel(
        "Life satisfaction\n"
        "(country- and year-demeaned)"
    )

    ax.set_title(
        "Within-country relationship between productive SDGs and happiness"
    )

    ax.grid(alpha=0.25)

    save_figure(
        fig,
        "Figure_2_Within_Relationship",
    )


def coefficient_plot(
    data: pd.DataFrame,
    label_column: str,
    coefficient_column: str,
    se_column: str,
    title: str,
    xlabel: str,
    filename: str,
) -> None:
    plot_data = data.copy().reset_index(drop=True)

    plot_data["lower"] = (
        plot_data[coefficient_column]
        - 1.96 * plot_data[se_column]
    )

    plot_data["upper"] = (
        plot_data[coefficient_column]
        + 1.96 * plot_data[se_column]
    )

    plot_data = plot_data.iloc[::-1].reset_index(drop=True)

    y_positions = np.arange(len(plot_data))

    fig_height = max(
        5.5,
        0.55 * len(plot_data) + 1.8,
    )

    fig, ax = plt.subplots(
        figsize=(9, fig_height)
    )

    errors = np.vstack(
        [
            plot_data[coefficient_column]
            - plot_data["lower"],
            plot_data["upper"]
            - plot_data[coefficient_column],
        ]
    )

    ax.errorbar(
        plot_data[coefficient_column],
        y_positions,
        xerr=errors,
        fmt="o",
        capsize=3,
    )

    ax.axvline(
        0,
        linewidth=0.9,
    )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(
        plot_data[label_column]
    )

    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(
        axis="x",
        alpha=0.25,
    )

    save_figure(
        fig,
        filename,
    )


def figure3_core_coefficients(
    portfolio: pd.DataFrame,
    temporal: pd.DataFrame,
) -> None:
    section("FIGURE 3 — CORE COEFFICIENTS")

    selections = [
        (
            portfolio,
            "A1_EconTech_NoControls",
            TARGET,
            "No controls",
        ),
        (
            portfolio,
            "A2_EconTech_Macro",
            TARGET,
            "GDP control",
        ),
        (
            portfolio,
            "A3_EconTech_Core",
            TARGET,
            "Core controls",
        ),
        (
            portfolio,
            "A4_EconTech_Extended",
            TARGET,
            "Extended controls",
        ),
        (
            portfolio,
            "B2_All_Portfolios",
            TARGET,
            "All portfolios jointly",
        ),
        (
            temporal,
            "T2_Lag1",
            f"{TARGET}_lag1",
            "One-year lag",
        ),
        (
            temporal,
            "T12_Balanced_Panel",
            TARGET,
            "Balanced panel",
        ),
    ]

    rows = []

    for source, model, variable, label in selections:
        sample = source[
            (source["model"] == model)
            & (source["variable"] == variable)
        ].copy()

        if (
            source is portfolio
            and "covariance" in sample.columns
        ):
            sample = sample[
                sample["covariance"]
                == "entity_clustered"
            ]

        if sample.empty:
            continue

        row = sample.iloc[0]

        rows.append(
            {
                "Label": label,
                "Coefficient": row["coefficient"],
                "SE": row["std_error"],
            }
        )

    plot_data = pd.DataFrame(rows)

    coefficient_plot(
        data=plot_data,
        label_column="Label",
        coefficient_column="Coefficient",
        se_column="SE",
        title=(
            "Productive capacity portfolio coefficients "
            "across specifications"
        ),
        xlabel="Coefficient and 95% confidence interval",
        filename="Figure_3_Core_Coefficient_Plot",
    )


def figure4_validation(
    validation: pd.DataFrame,
) -> None:
    section("FIGURE 4 — CURRENT VALIDATION")

    model_labels = {
        "V1_EconTech":
            "2015–2025 panel",
        "V3_EconTech_and_Total":
            "Controlling for total SDG",
        "V4_Nonoverlapping_Windows":
            "Non-overlapping windows",
        "V5_Cross_Section_2025":
            "2025 cross-section",
        "V7_EconTech_and_Balance":
            "Controlling for SDG balance",
    }

    sample = validation[
        validation["model"].isin(
            model_labels.keys()
        )
        & (
            validation["variable"]
            == TARGET
        )
    ].copy()

    sample["Label"] = sample[
        "model"
    ].map(model_labels)

    coefficient_plot(
        data=sample,
        label_column="Label",
        coefficient_column="coefficient",
        se_column="std_error",
        title=(
            "Current and external validation of the "
            "productive capacity portfolio"
        ),
        xlabel="Coefficient and 95% confidence interval",
        filename="Figure_4_Current_Validation",
    )


def figure5_reciprocal(
    reciprocal: pd.DataFrame,
) -> None:
    section("FIGURE 5 — RECIPROCAL DYNAMICS")

    selections = [
        (
            "R1_EconTech_to_Happiness",
            f"{TARGET}_lag1",
            "EconTech(t−1) → Happiness(t)",
        ),
        (
            "R2_Happiness_to_EconTech",
            "happiness_lag1",
            "Happiness(t−1) → EconTech(t)",
        ),
        (
            "R5_Balanced_EconTech_to_Happiness",
            f"{TARGET}_lag1",
            "Balanced: EconTech → Happiness",
        ),
        (
            "R6_Balanced_Happiness_to_EconTech",
            "happiness_lag1",
            "Balanced: Happiness → EconTech",
        ),
        (
            "R7_Standardized_EconTech_to_Happiness",
            f"{TARGET}_within_z_lag1",
            "Standardized EconTech → Happiness",
        ),
        (
            "R8_Standardized_Happiness_to_EconTech",
            "happiness_within_z_lag1",
            "Standardized Happiness → EconTech",
        ),
    ]

    rows = []

    for model, variable, label in selections:
        sample = reciprocal[
            (reciprocal["model"] == model)
            & (reciprocal["variable"] == variable)
        ]

        if sample.empty:
            continue

        row = sample.iloc[0]

        rows.append(
            {
                "Label": label,
                "Coefficient": row["coefficient"],
                "SE": row["std_error"],
            }
        )

    plot_data = pd.DataFrame(rows)

    coefficient_plot(
        data=plot_data,
        label_column="Label",
        coefficient_column="Coefficient",
        se_column="SE",
        title=(
            "Reciprocal development–well-being dynamics"
        ),
        xlabel="Coefficient and 95% confidence interval",
        filename="Figure_5_Reciprocal_Dynamics",
    )


def consistency_audit(
    portfolio: pd.DataFrame,
    validation: pd.DataFrame,
    temporal: pd.DataFrame,
    corrected: pd.DataFrame,
    culture_multiple: pd.DataFrame,
) -> pd.DataFrame:
    section("FINAL CONSISTENCY AUDIT")

    checks = []

    def add_check(
        name: str,
        passed: bool,
        detail: str,
    ) -> None:
        checks.append(
            {
                "Check": name,
                "Passed": bool(passed),
                "Detail": detail,
            }
        )

    main_row = extract_model_row(
        portfolio,
        "A3_EconTech_Core",
        TARGET,
        "entity_clustered",
    )

    add_check(
        "Main productive capacity coefficient is positive",
        (
            main_row is not None
            and main_row["coefficient"] > 0
        ),
        (
            f"Coefficient = {main_row['coefficient']:.4f}"
            if main_row is not None
            else "Model not found"
        ),
    )

    add_check(
        "Main coefficient is significant at 5%",
        (
            main_row is not None
            and main_row["p_value"] < 0.05
        ),
        (
            f"p-value = {main_row['p_value']:.4f}"
            if main_row is not None
            else "Model not found"
        ),
    )

    validation_row = extract_model_row(
        validation,
        "V1_EconTech",
        TARGET,
    )

    add_check(
        "2015–2025 validation is positive and significant",
        (
            validation_row is not None
            and validation_row["coefficient"] > 0
            and validation_row["p_value"] < 0.05
        ),
        (
            (
                f"Coefficient = "
                f"{validation_row['coefficient']:.4f}; "
                f"p-value = "
                f"{validation_row['p_value']:.4f}"
            )
            if validation_row is not None
            else "Model not found"
        ),
    )

    lag_row = extract_model_row(
        temporal,
        "T2_Lag1",
        f"{TARGET}_lag1",
    )

    add_check(
        "One-year lag is positive and significant",
        (
            lag_row is not None
            and lag_row["coefficient"] > 0
            and lag_row["p_value"] < 0.05
        ),
        (
            (
                f"Coefficient = "
                f"{lag_row['coefficient']:.4f}; "
                f"p-value = "
                f"{lag_row['p_value']:.4f}"
            )
            if lag_row is not None
            else "Model not found"
        ),
    )

    lead_row = extract_model_row(
        temporal,
        "T5_Lead1_Placebo",
        f"{TARGET}_lead1",
    )

    add_check(
        "Lead placebo is insignificant",
        (
            lead_row is not None
            and lead_row["p_value"] >= 0.05
        ),
        (
            (
                f"p-value = "
                f"{lead_row['p_value']:.4f}; "
                "significant lead requires cautious causal language"
            )
            if lead_row is not None
            else "Model not found"
        ),
    )

    trend_row = extract_model_row(
        corrected,
        "F2_Country_Specific_Trends",
        TARGET,
    )

    add_check(
        "Country-trend estimate remains significant",
        (
            trend_row is not None
            and trend_row["p_value"] < 0.05
        ),
        (
            (
                f"Coefficient = "
                f"{trend_row['coefficient']:.4f}; "
                f"p-value = "
                f"{trend_row['p_value']:.4f}"
            )
            if trend_row is not None
            else "Model not found"
        ),
    )

    adjusted_significant = (
        culture_multiple[
            "significant_fdr_5pct"
        ].astype(bool).sum()
    )

    add_check(
        "Culture moderation survives FDR correction",
        adjusted_significant > 0,
        (
            f"FDR-significant culture dimensions = "
            f"{adjusted_significant}"
        ),
    )

    audit = pd.DataFrame(checks)

    audit.to_csv(
        FINAL_TABLE_DIR
        / "Final_Consistency_Audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(audit.to_string(index=False))

    return audit


def build_manifest(
    tables: dict[str, pd.DataFrame],
    audit: pd.DataFrame,
) -> None:
    manifest = {
        "final_tables": sorted(
            path.name
            for path in FINAL_TABLE_DIR.glob("*.csv")
        ),
        "final_figures_png": sorted(
            path.name
            for path in FINAL_FIGURE_DIR.glob("*.png")
        ),
        "final_figures_pdf": sorted(
            path.name
            for path in FINAL_FIGURE_DIR.glob("*.pdf")
        ),
        "table_row_counts": {
            name: int(len(table))
            for name, table in tables.items()
        },
        "consistency_checks_passed": int(
            audit["Passed"].sum()
        ),
        "consistency_checks_total": int(
            len(audit)
        ),
        "interpretation_guardrail": (
            "Results support a robust association and "
            "predictive relationship between the "
            "productive capacity SDG portfolio and happiness. "
            "Significant leads, insignificant first differences, "
            "and attenuation under country-specific trends "
            "preclude strong causal claims."
        ),
    }

    with (
        OUTPUT_DIR
        / "final_results_manifest.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            manifest,
            file,
            indent=2,
            ensure_ascii=False,
        )


def main() -> None:
    section("LOADING INPUTS")

    annual = read_required(ANNUAL_DATA)
    current = read_required(CURRENT_DATA)

    inputs = {
        name: read_required(path)
        for name, path in INPUT_TABLES.items()
    }

    annual["year"] = pd.to_numeric(
        annual["year"],
        errors="coerce",
    )

    current["year"] = pd.to_numeric(
        current["year"],
        errors="coerce",
    )

    final_tables = {}

    final_tables["table1"] = (
        build_table1_descriptives(
            inputs["descriptives"]
        )
    )

    final_tables["table2"] = (
        build_table2_main_results(
            inputs["portfolio_key"],
            inputs["baseline_key"],
        )
    )

    final_tables["table3"] = (
        build_table3_decomposition(
            inputs["portfolio_key"],
            inputs["within_vif"],
        )
    )

    final_tables["table4"] = (
        build_table4_temporal(
            inputs["temporal"],
            inputs["temporal_corrected"],
        )
    )

    final_tables["table5"] = (
        build_table5_validation(
            inputs["current_validation"]
        )
    )

    final_tables["table6"] = (
        build_table6_culture(
            inputs["culture"],
            inputs["culture_multiple"],
        )
    )

    final_tables["table7"] = (
        build_table7_reciprocal(
            inputs["reciprocal"]
        )
    )

    figure1_annual_trends(annual)
    figure2_within_relationship(annual)

    figure3_core_coefficients(
        inputs["portfolio_key"],
        inputs["temporal"],
    )

    figure4_validation(
        inputs["current_validation"]
    )

    figure5_reciprocal(
        inputs["reciprocal"]
    )

    audit = consistency_audit(
        portfolio=inputs["portfolio_key"],
        validation=inputs["current_validation"],
        temporal=inputs["temporal"],
        corrected=inputs["temporal_corrected"],
        culture_multiple=inputs["culture_multiple"],
    )

    build_manifest(
        final_tables,
        audit,
    )

    section("OUTPUT SUMMARY")

    print("Final tables:")
    for path in sorted(
        FINAL_TABLE_DIR.glob("*.csv")
    ):
        print(f"  {path.name}")

    print("\nFinal figures:")
    for path in sorted(
        FINAL_FIGURE_DIR.glob("*.png")
    ):
        print(f"  {path.name}")

    print("\n" + "=" * 110)
    print(
        "NİHAİ TABLO VE GRAFİK PAKETİ TAMAMLANDI"
    )
    print("=" * 110)


if __name__ == "__main__":
    main()
