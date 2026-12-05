import pandas as pd
import numpy as np


# ---------------------------------------
# 1. PREPARE DATA
# ---------------------------------------

def prepare_data(df):

    data = df.copy()

    data["date"] = pd.to_datetime(
        data["date"],
        errors="coerce"
    )

    data["position"] = pd.to_numeric(
        data["position"],
        errors="coerce"
    )

    if "duration_minutes" not in data.columns:
        data["duration_minutes"] = (
            data["duration_ms"] / 60000
        )

    data["duration_category"] = pd.cut(
        data["duration_minutes"],
        bins=[0, 3, 4, float("inf")],
        labels=["Short (<3 min)", "Medium (3-4 min)", "Long (>4 min)"],
        include_lowest=True
    )

    data["content_type"] = np.where(
        data["is_explicit"].astype(bool),
        "Explicit",
        "Clean"
    )

    # Exclusive rank groups
    data["rank_tier"] = pd.cut(
        data["position"],
        bins=[0, 10, 25, 50],
        labels=["Top 10", "Ranks 11-25", "Ranks 26-50"]
    )

    return data.dropna(
        subset=[
            "position",
            "album_type",
            "content_type",
            "duration_category",
            "rank_tier"
        ]
    )


# ---------------------------------------
# 2. CALCULATE CATEGORY STATISTICS
# ---------------------------------------

def analyse_category(df, column, target_tier):

    target = df[df["rank_tier"] == target_tier]

    if target.empty:
        return pd.DataFrame()

    overall_distribution = (
        df[column]
        .value_counts(normalize=True)
    )

    target_distribution = (
        target[column]
        .value_counts(normalize=True)
    )

    result = (
        target.groupby(column, observed=False)
        .agg(
            appearances=("song", "count"),
            unique_songs=("song", "nunique"),
            unique_artists=("artist", "nunique"),
            average_position=("position", "mean")
        )
    )

    result["target_share_pct"] = (
        target_distribution * 100
    )

    result["overall_share_pct"] = (
        result.index.map(overall_distribution).astype(float) * 100
    )

    result["share_lift"] = (
        result["target_share_pct"] /
        result["overall_share_pct"].replace(0, np.nan)
    )

    result = result.reset_index()

    result = result.sort_values(
        ["target_share_pct", "unique_songs"],
        ascending=False
    )

    return result


# ---------------------------------------
# 3. GENERATE RECOMMENDATIONS
# ---------------------------------------

def generate_recommendations(df, target_tier):

    data = prepare_data(df)

    features = {
        "Release Format": "album_type",
        "Content Type": "content_type",
        "Song Duration": "duration_category"
    }

    recommendations = []

    for feature_name, column in features.items():

        stats = analyse_category(
            data,
            column,
            target_tier
        )

        if stats.empty:
            continue

        # Avoid recommendations based on tiny samples
        eligible = stats[
            stats["unique_songs"] >= 5
        ]

        if eligible.empty:
            recommendations.append({
                "Feature": feature_name,
                "Recommendation": "Insufficient data",
                "Target Share": "-",
                "Overall Share": "-",
                "Share Lift": "-",
                "Unique Songs": 0
            })
            continue

        best = eligible.iloc[0]

        recommendations.append({
            "Feature": feature_name,
            "Recommendation": str(best[column]),
            "Target Share": f"{best['target_share_pct']:.1f}%",
            "Overall Share": f"{best['overall_share_pct']:.1f}%",
            "Share Lift": f"{best['share_lift']:.2f}x",
            "Unique Songs": int(best["unique_songs"])
        })

    return pd.DataFrame(recommendations)


# ---------------------------------------
# 4. COMPLETE COMPARISON TABLE
# ---------------------------------------

def get_feature_analysis(df, target_tier):

    data = prepare_data(df)

    features = {
        "Release Format": "album_type",
        "Content Type": "content_type",
        "Song Duration": "duration_category"
    }

    results = []

    for feature_name, column in features.items():

        stats = analyse_category(
            data,
            column,
            target_tier
        )

        if not stats.empty:

            stats.insert(
                0,
                "Feature",
                feature_name
            )

            results.append(stats)

    if not results:
        return pd.DataFrame()

    return pd.concat(
        results,
        ignore_index=True
    )