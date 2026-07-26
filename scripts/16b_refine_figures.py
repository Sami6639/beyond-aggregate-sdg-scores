from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(
        encoding="utf-8",
        errors="replace",
    )

if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(
        encoding="utf-8",
        errors="replace",
    )


PROJECT_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = (
    PROJECT_DIR / "processed_data"
)

OUTPUT_DIR = (
    PROJECT_DIR / "outputs"
)

TABLE_DIR = (
    OUTPUT_DIR / "tables"
)

FINAL_FIGURE_DIR = (
    OUTPUT_DIR / "final_figures"
)

FINAL_FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


ANNUAL_DATA = (
    PROCESSED_DIR
    / "master_panel_annual_stable_2015_2023.csv"
)

RECIPROCAL_RESULTS = (
    TABLE_DIR
    / "table_reciprocal_dynamics_key_results.csv"
)

TARGET = (
    "economic_technology_portfolio_stable"
)


def section(title: str) -> None:
    print("\n" + "=" * 105)
    print(title)
    print("=" * 105)


def parse_strict_sample(
    series: pd.Series,
) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(
            [
                "true",
                "1",
                "yes",
            ]
        )
    )


def save_figure(
    figure: plt.Figure,
    filename: str,
) -> None:
    figure.savefig(
        FINAL_FIGURE_DIR
        / f"{filename}.png",
        dpi=300,
        bbox_inches="tight",
    )

    figure.savefig(
        FINAL_FIGURE_DIR
        / f"{filename}.pdf",
        bbox_inches="tight",
    )

    plt.close(figure)


def load_annual_data() -> pd.DataFrame:
    df = pd.read_csv(ANNUAL_DATA)

    df["year"] = pd.to_numeric(
        df["year"],
        errors="coerce",
    )

    df = df.dropna(
        subset=["year"]
    ).copy()

    df["year"] = df["year"].astype(int)

    if "strict_coverage_sample" in df.columns:
        strict = parse_strict_sample(
            df["strict_coverage_sample"]
        )

        df = df[strict].copy()

    numeric_columns = [
        "happiness",
        "sdg_index_stable",
        TARGET,
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    return df.sort_values(
        ["iso3c", "year"]
    ).reset_index(drop=True)


def balanced_annual_sample(
    df: pd.DataFrame,
) -> pd.DataFrame:
    required_years = set(
        range(2015, 2024)
    )

    country_years = (
        df.groupby("iso3c")["year"]
        .apply(
            lambda values: set(
                values.dropna().astype(int)
            )
        )
    )

    balanced_countries = (
        country_years[
            country_years.apply(
                lambda years:
                required_years.issubset(years)
            )
        ]
        .index
    )

    sample = df[
        df["iso3c"].isin(
            balanced_countries
        )
    ].copy()

    sample = sample.dropna(
        subset=[
            "happiness",
            "sdg_index_stable",
            TARGET,
        ]
    )

    complete_counts = (
        sample.groupby("iso3c")["year"]
        .nunique()
    )

    complete_countries = (
        complete_counts[
            complete_counts == 9
        ]
        .index
    )

    return sample[
        sample["iso3c"].isin(
            complete_countries
        )
    ].copy()


def standardize_series(
    series: pd.Series,
) -> pd.Series:
    standard_deviation = series.std(
        ddof=1
    )

    if (
        pd.isna(standard_deviation)
        or standard_deviation == 0
    ):
        return pd.Series(
            np.nan,
            index=series.index,
        )

    return (
        series - series.mean()
    ) / standard_deviation


def build_balanced_trend_figure(
    df: pd.DataFrame,
) -> None:
    section(
        "REFINED FIGURE 1 — BALANCED SAMPLE"
    )

    balanced = balanced_annual_sample(df)

    country_count = (
        balanced["iso3c"].nunique()
    )

    observation_count = len(balanced)

    print(
        f"Dengeli örneklem ülke sayısı: "
        f"{country_count:,}"
    )

    print(
        f"Dengeli örneklem gözlem sayısı: "
        f"{observation_count:,}"
    )

    annual_means = (
        balanced.groupby("year")
        .agg(
            life_satisfaction=(
                "happiness",
                "mean",
            ),
            total_sdg=(
                "sdg_index_stable",
                "mean",
            ),
            economic_technology=(
                TARGET,
                "mean",
            ),
        )
        .reset_index()
    )

    annual_means[
        "life_satisfaction_z"
    ] = standardize_series(
        annual_means[
            "life_satisfaction"
        ]
    )

    annual_means[
        "total_sdg_z"
    ] = standardize_series(
        annual_means[
            "total_sdg"
        ]
    )

    annual_means[
        "economic_technology_z"
    ] = standardize_series(
        annual_means[
            "economic_technology"
        ]
    )

    fig, ax = plt.subplots(
        figsize=(9, 5.5)
    )

    ax.plot(
        annual_means["year"],
        annual_means[
            "life_satisfaction_z"
        ],
        marker="o",
        label="Life satisfaction",
    )

    ax.plot(
        annual_means["year"],
        annual_means["total_sdg_z"],
        marker="s",
        label="Total SDG index",
    )

    ax.plot(
        annual_means["year"],
        annual_means[
            "economic_technology_z"
        ],
        marker="^",
        label=(
            "Productive capacity "
            "portfolio"
        ),
    )

    ax.axhline(
        0,
        linewidth=0.8,
    )

    ax.set_xlabel("Year")

    ax.set_ylabel(
        "Standardized annual mean"
    )

    ax.set_title(
        "Annual evolution of life satisfaction "
        "and SDG performance"
    )

    ax.legend(
        frameon=False,
        loc="best",
    )

    ax.grid(
        alpha=0.25,
    )

    note = (
        f"Balanced panel: {country_count} countries, "
        "2015–2023."
    )

    fig.text(
        0.5,
        0.01,
        note,
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0, 0.04, 1, 1]
    )

    save_figure(
        fig,
        "Figure_1_Annual_Trends_Refined",
    )


def load_reciprocal_results() -> pd.DataFrame:
    df = pd.read_csv(
        RECIPROCAL_RESULTS
    )

    numeric_columns = [
        "coefficient",
        "std_error",
        "p_value",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    return df


def select_row(
    df: pd.DataFrame,
    model: str,
    variable: str,
) -> pd.Series:
    sample = df[
        (df["model"] == model)
        & (df["variable"] == variable)
    ].copy()

    if sample.empty:
        raise ValueError(
            f"Sonuç bulunamadı: "
            f"{model} / {variable}"
        )

    return sample.iloc[0]


def coefficient_panel(
    ax: plt.Axes,
    data: pd.DataFrame,
    title: str,
    xlabel: str,
) -> None:
    plot_data = (
        data.copy()
        .iloc[::-1]
        .reset_index(drop=True)
    )

    y_positions = np.arange(
        len(plot_data)
    )

    coefficients = (
        plot_data["coefficient"]
        .to_numpy()
    )

    errors = (
        1.96
        * plot_data["std_error"]
        .to_numpy()
    )

    ax.errorbar(
        coefficients,
        y_positions,
        xerr=errors,
        fmt="o",
        capsize=3,
    )

    ax.axvline(
        0,
        linewidth=0.9,
    )

    ax.set_yticks(
        y_positions
    )

    ax.set_yticklabels(
        plot_data["label"]
    )

    ax.set_xlabel(xlabel)

    ax.set_title(title)

    ax.grid(
        axis="x",
        alpha=0.25,
    )


def build_reciprocal_panel_figure(
    reciprocal: pd.DataFrame,
) -> None:
    section(
        "REFINED FIGURE 5 — SEPARATED SCALES"
    )

    panel_a_specs = [
        (
            "R1_EconTech_to_Happiness",
            f"{TARGET}_lag1",
            (
                "EconTech(t−1) → "
                "Life satisfaction(t)"
            ),
        ),
        (
            "R2_Happiness_to_EconTech",
            "happiness_lag1",
            (
                "Life satisfaction(t−1) → "
                "EconTech(t)"
            ),
        ),
        (
            (
                "R5_Balanced_"
                "EconTech_to_Happiness"
            ),
            f"{TARGET}_lag1",
            (
                "Balanced: EconTech → "
                "Life satisfaction"
            ),
        ),
        (
            (
                "R6_Balanced_"
                "Happiness_to_EconTech"
            ),
            "happiness_lag1",
            (
                "Balanced: Life satisfaction "
                "→ EconTech"
            ),
        ),
    ]

    panel_b_specs = [
        (
            (
                "R7_Standardized_"
                "EconTech_to_Happiness"
            ),
            f"{TARGET}_within_z_lag1",
            (
                "EconTech(t−1) → "
                "Life satisfaction(t)"
            ),
        ),
        (
            (
                "R8_Standardized_"
                "Happiness_to_EconTech"
            ),
            "happiness_within_z_lag1",
            (
                "Life satisfaction(t−1) → "
                "EconTech(t)"
            ),
        ),
    ]

    panel_a_rows = []

    for model, variable, label in panel_a_specs:
        row = select_row(
            reciprocal,
            model,
            variable,
        )

        panel_a_rows.append(
            {
                "label": label,
                "coefficient":
                    row["coefficient"],
                "std_error":
                    row["std_error"],
            }
        )

    panel_b_rows = []

    for model, variable, label in panel_b_specs:
        row = select_row(
            reciprocal,
            model,
            variable,
        )

        panel_b_rows.append(
            {
                "label": label,
                "coefficient":
                    row["coefficient"],
                "std_error":
                    row["std_error"],
            }
        )

    panel_a = pd.DataFrame(
        panel_a_rows
    )

    panel_b = pd.DataFrame(
        panel_b_rows
    )

    fig, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(10, 8.5),
    )

    coefficient_panel(
        ax=axes[0],
        data=panel_a,
        title=(
            "Panel A. Unstandardized "
            "reciprocal estimates"
        ),
        xlabel=(
            "Coefficient and 95% "
            "confidence interval"
        ),
    )

    coefficient_panel(
        ax=axes[1],
        data=panel_b,
        title=(
            "Panel B. Standardized "
            "within-country estimates"
        ),
        xlabel=(
            "Standardized coefficient and "
            "95% confidence interval"
        ),
    )

    fig.suptitle(
        "Reciprocal development–well-being dynamics",
        fontsize=15,
        y=0.995,
    )

    fig.text(
        0.5,
        0.01,
        (
            "Panel A coefficients are expressed "
            "in original units; Panel B coefficients "
            "are standardized and should not be "
            "compared directly with Panel A."
        ),
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0, 0.04, 1, 0.97]
    )

    save_figure(
        fig,
        "Figure_5_Reciprocal_Dynamics_Refined",
    )


def main() -> None:
    annual = load_annual_data()

    reciprocal = (
        load_reciprocal_results()
    )

    build_balanced_trend_figure(
        annual
    )

    build_reciprocal_panel_figure(
        reciprocal
    )

    print("\n" + "=" * 105)
    print(
        "RAFİNE EDİLMİŞ GRAFİKLER TAMAMLANDI"
    )
    print("=" * 105)


if __name__ == "__main__":
    main()
