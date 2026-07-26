from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS
from scipy import stats
from statsmodels.stats.multitest import multipletests


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "processed_data"
OUTPUT_DIR = PROJECT_DIR / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"

TABLE_DIR.mkdir(parents=True, exist_ok=True)


DATA_FILE = (
    PROCESSED_DIR
    / "master_panel_culture_stable_2015_2023.csv"
)


TARGET = "economic_technology_portfolio_stable"

CORE_CONTROLS = [
    "log_gdp_whr",
    "social_support",
    "healthy_life_expectancy",
    "freedom",
    "generosity",
    "corruption_perception",
]


CULTURE_LABELS = {
    "UA": "Uncertainty avoidance",
    "FO": "Future orientation",
    "PD": "Power distance",
    "IC1": "Institutional collectivism",
    "HO": "Humane orientation",
    "PO": "Performance orientation",
    "IC2": "In-group collectivism",
    "GE": "Gender egalitarianism",
    "AS": "Assertiveness",
}


PRIMARY_CULTURE_VARIABLES = [
    "FO",
    "UA",
    "IC1",
    "PD",
]


ALL_CULTURE_VARIABLES = list(
    CULTURE_LABELS.keys()
)


def section(title: str) -> None:
    print("\n" + "=" * 110)
    print(title)
    print("=" * 110)


def stars(p_value: float) -> str:
    if pd.isna(p_value):
        return ""

    if p_value < 0.01:
        return "***"

    if p_value < 0.05:
        return "**"

    if p_value < 0.10:
        return "*"

    return ""


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE)

    df = df[
        df["strict_coverage_sample"].astype(bool)
    ].copy()

    df["year"] = pd.to_numeric(
        df["year"],
        errors="coerce",
    )

    df = df.dropna(subset=["year"])
    df["year"] = df["year"].astype(int)

    numeric_columns = [
        "happiness",
        TARGET,
        *CORE_CONTROLS,
        *ALL_CULTURE_VARIABLES,
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    df = df.sort_values(
        ["iso3c", "year"]
    ).reset_index(drop=True)

    return df


def standardize_culture(
    df: pd.DataFrame,
) -> pd.DataFrame:
    result = df.copy()

    country_level = (
        result[
            [
                "iso3c",
                *ALL_CULTURE_VARIABLES,
            ]
        ]
        .drop_duplicates("iso3c")
        .copy()
    )

    for variable in ALL_CULTURE_VARIABLES:
        mean_value = country_level[
            variable
        ].mean()

        std_value = country_level[
            variable
        ].std(ddof=1)

        result[f"{variable}_z"] = (
            result[variable] - mean_value
        ) / std_value

        result[f"{TARGET}_x_{variable}_z"] = (
            result[TARGET]
            * result[f"{variable}_z"]
        )

    return result


def prepare_panel(
    df: pd.DataFrame,
    dependent: str,
    regressors: list[str],
) -> pd.DataFrame:
    required = [
        "iso3c",
        "year",
        dependent,
        *regressors,
    ]

    return (
        df[required]
        .dropna()
        .copy()
        .set_index(["iso3c", "year"])
    )


def estimate_twfe(
    df: pd.DataFrame,
    model_name: str,
    regressors: list[str],
    covariance: str = "entity_clustered",
) -> tuple[object, pd.DataFrame]:
    model_df = prepare_panel(
        df=df,
        dependent="happiness",
        regressors=regressors,
    )

    formula = (
        "happiness ~ 1 + "
        + " + ".join(regressors)
        + " + EntityEffects + TimeEffects"
    )

    model = PanelOLS.from_formula(
        formula=formula,
        data=model_df,
        drop_absorbed=True,
    )

    if covariance == "entity_clustered":
        result = model.fit(
            cov_type="clustered",
            cluster_entity=True,
        )

    elif covariance == "two_way_clustered":
        result = model.fit(
            cov_type="clustered",
            cluster_entity=True,
            cluster_time=True,
        )

    elif covariance == "driscoll_kraay":
        result = model.fit(
            cov_type="kernel",
            kernel="bartlett",
            bandwidth=2,
        )

    else:
        result = model.fit(
            cov_type="robust",
        )

    rows = []

    for variable in result.params.index:
        rows.append(
            {
                "model": model_name,
                "variable": variable,
                "coefficient": float(
                    result.params[variable]
                ),
                "std_error": float(
                    result.std_errors[variable]
                ),
                "t_stat": float(
                    result.tstats[variable]
                ),
                "p_value": float(
                    result.pvalues[variable]
                ),
                "stars": stars(
                    result.pvalues[variable]
                ),
                "observations": int(result.nobs),
                "entities": int(
                    model_df.index
                    .get_level_values("iso3c")
                    .nunique()
                ),
                "within_r2": float(
                    result.rsquared_within
                ),
                "covariance": covariance,
            }
        )

    return result, pd.DataFrame(rows)


def run_single_interaction_models(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    section("TEKİL KÜLTÜREL MODERASYON MODELLERİ")

    outputs = []
    fitted_models = {}

    for culture_variable in ALL_CULTURE_VARIABLES:
        interaction = (
            f"{TARGET}_x_{culture_variable}_z"
        )

        regressors = [
            TARGET,
            interaction,
            *CORE_CONTROLS,
        ]

        for covariance in [
            "entity_clustered",
            "two_way_clustered",
            "driscoll_kraay",
        ]:
            model_name = (
                f"CULT_{culture_variable}_"
                f"{covariance}"
            )

            try:
                result, table = estimate_twfe(
                    df=df,
                    model_name=model_name,
                    regressors=regressors,
                    covariance=covariance,
                )

                outputs.append(table)

                if covariance == "entity_clustered":
                    fitted_models[
                        culture_variable
                    ] = result

                print(
                    f"{culture_variable}: "
                    f"{interaction} = "
                    f"{result.params.get(interaction, np.nan):.4f}, "
                    f"p = "
                    f"{result.pvalues.get(interaction, np.nan):.4f}"
                )

            except Exception as exc:
                print(
                    f"HATA — {model_name}: {exc}"
                )

    if not outputs:
        raise RuntimeError(
            "Tekil kültürel moderasyon modelleri çalışmadı."
        )

    return (
        pd.concat(
            outputs,
            ignore_index=True,
        ),
        fitted_models,
    )


def multiple_testing_adjustment(
    results: pd.DataFrame,
) -> pd.DataFrame:
    section("ÇOKLU TEST DÜZELTMESİ")

    rows = []

    clustered = results[
        results["covariance"]
        == "entity_clustered"
    ].copy()

    for culture_variable in ALL_CULTURE_VARIABLES:
        interaction = (
            f"{TARGET}_x_{culture_variable}_z"
        )

        row = clustered[
            clustered["variable"] == interaction
        ]

        if row.empty:
            continue

        record = row.iloc[0]

        rows.append(
            {
                "culture_variable": culture_variable,
                "culture_label": CULTURE_LABELS[
                    culture_variable
                ],
                "coefficient": record[
                    "coefficient"
                ],
                "std_error": record[
                    "std_error"
                ],
                "p_value_raw": record[
                    "p_value"
                ],
                "observations": int(
                    record["observations"]
                ),
                "entities": int(
                    record["entities"]
                ),
            }
        )

    adjustment = pd.DataFrame(rows)

    if not adjustment.empty:
        adjustment["p_value_fdr"] = (
            multipletests(
                adjustment["p_value_raw"],
                alpha=0.05,
                method="fdr_bh",
            )[1]
        )

        adjustment["p_value_holm"] = (
            multipletests(
                adjustment["p_value_raw"],
                alpha=0.05,
                method="holm",
            )[1]
        )

        adjustment["significant_fdr_5pct"] = (
            adjustment["p_value_fdr"] < 0.05
        )

        adjustment["significant_holm_5pct"] = (
            adjustment["p_value_holm"] < 0.05
        )

    print(
        adjustment
        .sort_values("p_value_raw")
        .round(4)
        .to_string(index=False)
    )

    adjustment.to_csv(
        TABLE_DIR
        / "table_culture_multiple_testing.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return adjustment


def marginal_effects(
    fitted_models: dict,
) -> pd.DataFrame:
    section("MARJİNAL ETKİLER")

    rows = []

    moderator_levels = {
        "Low (-1 SD)": -1.0,
        "Mean": 0.0,
        "High (+1 SD)": 1.0,
    }

    for culture_variable, result in fitted_models.items():
        interaction = (
            f"{TARGET}_x_{culture_variable}_z"
        )

        if (
            TARGET not in result.params.index
            or interaction not in result.params.index
        ):
            continue

        beta_target = result.params[TARGET]
        beta_interaction = result.params[
            interaction
        ]

        covariance_matrix = result.cov

        var_target = covariance_matrix.loc[
            TARGET,
            TARGET,
        ]

        var_interaction = covariance_matrix.loc[
            interaction,
            interaction,
        ]

        covariance_term = covariance_matrix.loc[
            TARGET,
            interaction,
        ]

        for level_name, level_value in (
            moderator_levels.items()
        ):
            effect = (
                beta_target
                + level_value
                * beta_interaction
            )

            variance = (
                var_target
                + level_value**2
                * var_interaction
                + 2
                * level_value
                * covariance_term
            )

            std_error = (
                np.sqrt(variance)
                if variance >= 0
                else np.nan
            )

            t_stat = (
                effect / std_error
                if std_error
                and not pd.isna(std_error)
                else np.nan
            )

            p_value = (
                2
                * (
                    1
                    - stats.norm.cdf(
                        abs(t_stat)
                    )
                )
                if not pd.isna(t_stat)
                else np.nan
            )

            rows.append(
                {
                    "culture_variable":
                        culture_variable,
                    "culture_label":
                        CULTURE_LABELS[
                            culture_variable
                        ],
                    "moderator_level":
                        level_name,
                    "moderator_z":
                        level_value,
                    "marginal_effect":
                        effect,
                    "std_error":
                        std_error,
                    "t_stat":
                        t_stat,
                    "p_value":
                        p_value,
                    "stars":
                        stars(p_value),
                }
            )

    table = pd.DataFrame(rows)

    print(
        table[
            table[
                "culture_variable"
            ].isin(
                PRIMARY_CULTURE_VARIABLES
            )
        ]
        .round(4)
        .to_string(index=False)
    )

    table.to_csv(
        TABLE_DIR
        / "table_culture_marginal_effects.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return table


def run_primary_joint_model(
    df: pd.DataFrame,
) -> pd.DataFrame:
    section("ÖNCELİKLİ KÜLTÜR BOYUTLARI ORTAK MODELİ")

    interactions = [
        f"{TARGET}_x_{variable}_z"
        for variable in PRIMARY_CULTURE_VARIABLES
    ]

    regressors = [
        TARGET,
        *interactions,
        *CORE_CONTROLS,
    ]

    outputs = []

    for covariance in [
        "entity_clustered",
        "two_way_clustered",
        "driscoll_kraay",
    ]:
        try:
            _, table = estimate_twfe(
                df=df,
                model_name=(
                    "CULT_Primary_Joint_"
                    + covariance
                ),
                regressors=regressors,
                covariance=covariance,
            )

            outputs.append(table)

        except Exception as exc:
            print(
                f"HATA — ortak model / "
                f"{covariance}: {exc}"
            )

    if not outputs:
        return pd.DataFrame()

    result = pd.concat(
        outputs,
        ignore_index=True,
    )

    key_rows = result[
        result["variable"].isin(
            [TARGET, *interactions]
        )
    ]

    print(
        key_rows[
            [
                "model",
                "variable",
                "coefficient",
                "std_error",
                "p_value",
                "stars",
                "observations",
                "entities",
                "covariance",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    return result


def run_cluster_models(
    df: pd.DataFrame,
) -> pd.DataFrame:
    section("GLOBE KÜLTÜR KÜMELERİ")

    if "culture_cluster" not in df.columns:
        print(
            "culture_cluster sütunu bulunamadı."
        )
        return pd.DataFrame()

    cluster_counts = (
        df[
            ["iso3c", "culture_cluster"]
        ]
        .drop_duplicates("iso3c")
        ["culture_cluster"]
        .value_counts()
    )

    print("Kültür kümelerine göre ülke sayıları:")
    print(cluster_counts.to_string())

    rows = []

    for cluster_name, country_count in (
        cluster_counts.items()
    ):
        if country_count < 5:
            print(
                f"Atlandı: {cluster_name} "
                f"({country_count} ülke)"
            )
            continue

        sample = df[
            df["culture_cluster"]
            == cluster_name
        ].copy()

        try:
            result, _ = estimate_twfe(
                df=sample,
                model_name=(
                    f"CLUSTER_{cluster_name}"
                ),
                regressors=[
                    TARGET,
                    *CORE_CONTROLS,
                ],
                covariance="entity_clustered",
            )

            rows.append(
                {
                    "culture_cluster":
                        cluster_name,
                    "coefficient":
                        result.params[TARGET],
                    "std_error":
                        result.std_errors[
                            TARGET
                        ],
                    "p_value":
                        result.pvalues[TARGET],
                    "stars":
                        stars(
                            result.pvalues[
                                TARGET
                            ]
                        ),
                    "observations":
                        int(result.nobs),
                    "countries":
                        int(country_count),
                    "within_r2":
                        result.rsquared_within,
                }
            )

        except Exception as exc:
            print(
                f"HATA — küme {cluster_name}: "
                f"{exc}"
            )

    table = pd.DataFrame(rows)

    if not table.empty:
        print(
            table
            .sort_values(
                "coefficient",
                ascending=False,
            )
            .round(4)
            .to_string(index=False)
        )

        table.to_csv(
            TABLE_DIR
            / "table_culture_cluster_models.csv",
            index=False,
            encoding="utf-8-sig",
        )

    return table


def summarize_key_results(
    single_results: pd.DataFrame,
    joint_results: pd.DataFrame,
) -> pd.DataFrame:
    section("ANA KÜLTÜREL MODERASYON SONUÇLARI")

    frames = []

    if not single_results.empty:
        single_key = single_results[
            (
                single_results["covariance"]
                == "entity_clustered"
            )
            & (
                single_results[
                    "variable"
                ].str.contains(
                    f"{TARGET}_x_",
                    regex=False,
                )
            )
        ].copy()

        single_key["analysis"] = (
            "Separate interaction"
        )

        frames.append(single_key)

    if not joint_results.empty:
        joint_key = joint_results[
            (
                joint_results["covariance"]
                == "entity_clustered"
            )
            & (
                joint_results[
                    "variable"
                ].str.contains(
                    f"{TARGET}_x_",
                    regex=False,
                )
            )
        ].copy()

        joint_key["analysis"] = (
            "Primary joint model"
        )

        frames.append(joint_key)

    if not frames:
        return pd.DataFrame()

    summary = pd.concat(
        frames,
        ignore_index=True,
    )

    summary["estimate"] = (
        summary["coefficient"]
        .round(4)
        .astype(str)
        + summary["stars"]
    )

    print(
        summary[
            [
                "analysis",
                "model",
                "variable",
                "estimate",
                "std_error",
                "p_value",
                "observations",
                "entities",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    summary.to_csv(
        TABLE_DIR
        / "table_culture_moderation_key_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return summary


def main() -> None:
    df = load_data()
    df = standardize_culture(df)

    section("ÖRNEKLEM")
    print(f"Gözlem sayısı: {len(df):,}")
    print(
        f"Ülke sayısı: "
        f"{df['iso3c'].nunique():,}"
    )
    print(
        f"Dönem: {df['year'].min()}–"
        f"{df['year'].max()}"
    )

    single_results, fitted_models = (
        run_single_interaction_models(df)
    )

    adjustment = multiple_testing_adjustment(
        single_results
    )

    marginal_table = marginal_effects(
        fitted_models
    )

    joint_results = run_primary_joint_model(
        df
    )

    cluster_results = run_cluster_models(
        df
    )

    all_results = pd.concat(
        [
            single_results,
            joint_results,
        ],
        ignore_index=True,
    )

    all_results.to_csv(
        TABLE_DIR
        / "table_culture_moderation_all_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    key_results = summarize_key_results(
        single_results=single_results,
        joint_results=joint_results,
    )

    metadata = {
        "observations": int(len(df)),
        "countries": int(
            df["iso3c"].nunique()
        ),
        "period": [
            int(df["year"].min()),
            int(df["year"].max()),
        ],
        "primary_culture_variables":
            PRIMARY_CULTURE_VARIABLES,
        "all_culture_variables":
            ALL_CULTURE_VARIABLES,
        "separate_models_completed":
            sorted(
                single_results[
                    "model"
                ].unique().tolist()
            ),
        "joint_models_completed":
            (
                sorted(
                    joint_results[
                        "model"
                    ].unique().tolist()
                )
                if not joint_results.empty
                else []
            ),
        "cluster_models_completed":
            (
                cluster_results[
                    "culture_cluster"
                ].tolist()
                if not cluster_results.empty
                else []
            ),
    }

    with (
        OUTPUT_DIR
        / "culture_moderation_summary.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 110)
    print(
        "KÜLTÜREL MODERASYON ANALİZLERİ TAMAMLANDI"
    )
    print("=" * 110)


if __name__ == "__main__":
    main()