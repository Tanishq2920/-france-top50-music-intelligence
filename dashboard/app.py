# ============================================================
# ATLANTIC FRANCE TOP 50 - INTERACTIVE ANALYTICS DASHBOARD
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.recommendation_engine import (
    generate_recommendations,
    get_feature_analysis
)


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="France Top 50 Analytics",
    page_icon="🎵",
    layout="wide"
)


# ============================================================
# 2. CUSTOM STYLING
# ============================================================

st.markdown("""
<style>

.main {
    background-color: #0e1117;
}

.block-container {
    padding-top: 2rem;
}

.metric-card {
    background-color: #1c212b;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #30363d;
}

h1, h2, h3 {
    color: #ffffff;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. LOAD DATASET
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Prefer the current processed dataset. Fall back to the alternate filename
# if the preferred file is not present.
DATA_CANDIDATES = [
    PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv",
    PROJECT_ROOT / "data" / "processed" / "final_cleaned_data.csv",
]

DATA_PATH = next(
    (path for path in DATA_CANDIDATES if path.exists()),
    DATA_CANDIDATES[0]
)

@st.cache_data
def load_data():

    data = pd.read_csv(DATA_PATH)

    required_columns = [
        "date", "position", "song", "artist", "popularity",
        "duration_ms", "album_type", "total_tracks", "is_explicit"
    ]
    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(missing_columns)
        )

    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["position"] = pd.to_numeric(data["position"], errors="coerce")
    data["popularity"] = pd.to_numeric(data["popularity"], errors="coerce")
    data["duration_ms"] = pd.to_numeric(data["duration_ms"], errors="coerce")
    data["total_tracks"] = pd.to_numeric(data["total_tracks"], errors="coerce")

    # Correctly parse CSV booleans, including text values such as "False".
    if data["is_explicit"].dtype != bool:
        explicit_values = (
            data["is_explicit"]
            .astype(str)
            .str.strip()
            .str.lower()
        )
        data["is_explicit"] = explicit_values.isin(
            ["true", "1", "yes", "y"]
        )

    if "duration_minutes" not in data.columns:
        data["duration_minutes"] = data["duration_ms"] / 60000
    else:
        data["duration_minutes"] = pd.to_numeric(
            data["duration_minutes"], errors="coerce"
        )

    # Use the project's stated duration boundaries:
    # Short < 3 min, Medium 3–4 min (inclusive), Long > 4 min.
    data["duration_category"] = np.select(
        [
            data["duration_minutes"] < 3,
            data["duration_minutes"].between(3, 4, inclusive="both"),
            data["duration_minutes"] > 4
        ],
        ["Short", "Medium", "Long"],
        default="Unknown"
    )

    data["year_month"] = data["date"].dt.to_period("M").astype(str)

    # Remove rows that cannot be plotted or grouped reliably.
    data = data.dropna(
        subset=["date", "position", "song", "artist", "duration_minutes"]
    ).copy()

    data["position"] = data["position"].astype(int)

    return data


if not DATA_PATH.exists():

    expected_paths = "\\n".join(str(path) for path in DATA_CANDIDATES)
    st.error(
        "Dataset not found. Place cleaned_data.csv or "
        "final_cleaned_data.csv inside data/processed/.\\n\\n"
        f"Checked paths:\\n{expected_paths}"
    )

    st.stop()


df = load_data()


# ============================================================
# 4. SIDEBAR FILTERS
# ============================================================

st.sidebar.title("🎵 Dashboard Filters")

st.sidebar.markdown("---")

min_date = df["date"].min().date()
max_date = df["date"].max().date()

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if isinstance(date_range, (tuple, list)) and len(date_range) == 2:

    start_date, end_date = date_range

    filtered_df = df[
        (df["date"].dt.date >= start_date) &
        (df["date"].dt.date <= end_date)
    ].copy()

else:

    filtered_df = df.copy()


album_options = sorted(
    filtered_df["album_type"].dropna().unique()
)

selected_albums = st.sidebar.multiselect(
    "Album Type",
    album_options,
    default=album_options
)

filtered_df = filtered_df[
    filtered_df["album_type"].isin(selected_albums)
]


content_options = ["Clean", "Explicit"]

selected_content = st.sidebar.multiselect(
    "Content Type",
    content_options,
    default=content_options
)

content_labels = filtered_df["is_explicit"].map({
    True: "Explicit",
    False: "Clean"
})

filtered_df = filtered_df[
    content_labels.isin(selected_content)
].copy()


if filtered_df.empty:

    st.warning("No records match the selected filters.")
    st.stop()


# ============================================================
# 5. DASHBOARD HEADER
# ============================================================

st.title("🎵 France Top 50 — Music Intelligence Dashboard")

st.markdown(
    """
    **Audience Sensitivity, Content Compliance & Format Preference Analysis**

    Explore playlist representation, content classification,
    release formats, artist appearances and ranking patterns.
    """
)

st.markdown("---")


# ============================================================
# 6. KEY PERFORMANCE INDICATORS
# ============================================================

total_records = len(filtered_df)

unique_songs = filtered_df["song"].nunique()

unique_artists = filtered_df["artist"].nunique()

avg_popularity = filtered_df["popularity"].mean()

avg_duration = filtered_df["duration_minutes"].mean()

avg_position = filtered_df["position"].mean()


col1, col2, col3, col4, col5 = st.columns(5)

col1.metric(
    "Total Appearances",
    f"{total_records:,}"
)

col2.metric(
    "Unique Songs",
    f"{unique_songs:,}"
)

col3.metric(
    "Artist Strings",
    f"{unique_artists:,}"
)

col4.metric(
    "Avg Popularity",
    f"{avg_popularity:.2f}"
)

col5.metric(
    "Avg Duration",
    f"{avg_duration:.2f} min"
)


st.markdown("---")


# ============================================================
# 7. CONTENT ANALYSIS
# ============================================================

st.header("1. Content Sensitivity Analysis")

content_df = (
    filtered_df["is_explicit"]
    .value_counts()
    .rename_axis("Explicit")
    .reset_index(name="Count")
)

content_df["Content Type"] = content_df["Explicit"].map({
    True: "Explicit",
    False: "Clean"
})

content_col1, content_col2 = st.columns(2)


with content_col1:

    fig = px.pie(
        content_df,
        names="Content Type",
        values="Count",
        title="Explicit vs Clean Content",
        hole=0.45
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


with content_col2:

    content_performance = (
        filtered_df.groupby("is_explicit")
        .agg(
            Average_Popularity=("popularity", "mean"),
            Average_Position=("position", "mean"),
            Total_Appearances=("song", "count")
        )
        .reset_index()
    )

    content_performance["Content Type"] = (
        content_performance["is_explicit"]
        .map({True: "Explicit", False: "Clean"})
    )

    fig = px.bar(
        content_performance,
        x="Content Type",
        y="Average_Popularity",
        title="Average Popularity by Content Type",
        text_auto=".2f"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ============================================================
# 8. RELEASE FORMAT ANALYSIS
# ============================================================

st.header("2. Release Format Analysis")

album_analysis = (
    filtered_df.groupby("album_type")
    .agg(
        Appearances=("song", "count"),
        Average_Popularity=("popularity", "mean"),
        Average_Position=("position", "mean"),
        Average_Tracks=("total_tracks", "mean")
    )
    .reset_index()
)

format_col1, format_col2 = st.columns(2)


with format_col1:

    fig = px.bar(
        album_analysis,
        x="album_type",
        y="Appearances",
        title="Playlist Appearances by Release Format",
        text_auto=True
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


with format_col2:

    fig = px.bar(
        album_analysis,
        x="album_type",
        y="Average_Popularity",
        title="Average Popularity by Release Format",
        text_auto=".2f"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

st.dataframe(
    album_analysis,
    use_container_width=True
)


# ============================================================
# 9. SONG DURATION ANALYSIS
# ============================================================

st.header("3. Song Duration Analysis")

duration_col1, duration_col2 = st.columns(2)


with duration_col1:

    fig = px.histogram(
        filtered_df,
        x="duration_minutes",
        nbins=30,
        title="Song Duration Distribution",
        labels={
            "duration_minutes": "Duration (Minutes)"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


with duration_col2:

    duration_category = (
        filtered_df["duration_category"]
        .value_counts()
        .reset_index()
    )

    duration_category.columns = [
        "Duration Category",
        "Appearances"
    ]

    fig = px.bar(
        duration_category,
        x="Duration Category",
        y="Appearances",
        title="Duration Category Distribution",
        text_auto=True
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ============================================================
# 10. ARTIST ANALYSIS
# ============================================================

st.header("4. Artist Analysis")

artist_analysis = (
    filtered_df.groupby("artist")
    .agg(
        Appearances=("song", "count"),
        Average_Popularity=("popularity", "mean"),
        Average_Position=("position", "mean")
    )
    .sort_values(
        "Appearances",
        ascending=False
    )
    .head(15)
    .reset_index()
)

fig = px.bar(
    artist_analysis.sort_values("Appearances"),
    x="Appearances",
    y="artist",
    orientation="h",
    title="Top 15 Artist Strings by Playlist Appearances",
    hover_data=[
        "Average_Popularity",
        "Average_Position"
    ]
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.caption(
    "Collaborative artist names are treated as combined artist strings."
)


# ============================================================
# 11. RANKING ANALYSIS
# ============================================================

st.header("5. Playlist Ranking Analysis")


def categorize_rank(position):

    if position <= 10:
        return "Top 10"

    elif position <= 25:
        return "Top 11–25"

    return "Top 26–50"


filtered_df["rank_tier"] = (
    filtered_df["position"]
    .apply(categorize_rank)
)


rank_analysis = (
    filtered_df.groupby("rank_tier")
    .agg(
        Appearances=("song", "count"),
        Average_Popularity=("popularity", "mean"),
        Average_Duration=("duration_minutes", "mean"),
        Explicit_Percentage=(
            "is_explicit",
            lambda x: x.mean() * 100
        )
    )
    .reset_index()
)


rank_col1, rank_col2 = st.columns(2)


with rank_col1:

    fig = px.bar(
        rank_analysis,
        x="rank_tier",
        y="Appearances",
        title="Appearances by Ranking Tier",
        text_auto=True
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


with rank_col2:

    fig = px.bar(
        rank_analysis,
        x="rank_tier",
        y="Average_Popularity",
        title="Average Popularity by Ranking Tier",
        text_auto=".2f"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ============================================================
# 12. TIME SERIES ANALYSIS
# ============================================================

st.header("6. Monthly Trends")

monthly_analysis = (
    filtered_df.groupby("year_month")
    .agg(
        Average_Popularity=("popularity", "mean"),
        Explicit_Percentage=(
            "is_explicit",
            lambda x: x.mean() * 100
        ),
        Appearances=("song", "count")
    )
    .reset_index()
    .sort_values("year_month")
)


fig = px.line(
    monthly_analysis,
    x="year_month",
    y="Average_Popularity",
    markers=True,
    title="Monthly Average Popularity Trend"
)

st.plotly_chart(
    fig,
    use_container_width=True
)


fig = px.line(
    monthly_analysis,
    x="year_month",
    y="Explicit_Percentage",
    markers=True,
    title="Monthly Explicit Content Representation"
)

st.plotly_chart(
    fig,
    use_container_width=True
)


# ============================================================
# 13. POPULARITY VS RANKING
# ============================================================

st.header("7. Popularity vs Playlist Position")

fig = px.scatter(
    filtered_df,
    x="popularity",
    y="position",
    color="album_type",
    hover_data=[
        "song",
        "artist",
        "date"
    ],
    title="Spotify Popularity vs Playlist Position"
)

fig.update_yaxes(
    autorange="reversed"
)

st.plotly_chart(
    fig,
    use_container_width=True
)


# ============================================================
# 14. TOP SONGS TABLE
# ============================================================

st.header("8. Dataset Explorer")

search_song = st.text_input(
    "Search by song or artist"
)

display_df = filtered_df.copy()

if search_song:

    search_mask = (
        display_df["song"].str.contains(
            search_song,
            case=False,
            na=False
        ) |
        display_df["artist"].str.contains(
            search_song,
            case=False,
            na=False
        )
    )

    display_df = display_df[search_mask]


st.dataframe(
    display_df[
        [
            "date",
            "position",
            "song",
            "artist",
            "popularity",
            "album_type",
            "duration_minutes",
            "is_explicit"
        ]
    ].sort_values(
        ["date", "position"]
    ),
    use_container_width=True,
    height=450
)


# ============================================================
# 15. DOWNLOAD FILTERED DATA
# ============================================================

st.download_button(
    label="Download Filtered Dataset CSV",
    data=filtered_df.to_csv(index=False).encode("utf-8"),
    file_name="france_top50_filtered.csv",
    mime="text/csv"
)
# ==========================================
# MUSIC RELEASE INTELLIGENCE
# ==========================================

st.markdown("---")

st.header("🎯 Music Release Intelligence")

st.write(
    "Explore historical characteristics of songs "
    "appearing in different France Top 50 rank groups."
)

st.info(
    "These recommendations describe historical playlist "
    "associations. They do not guarantee future chart performance."
)

# Rank selector

selected_tier = st.selectbox(
    "Select Target Ranking Category",
    [
        "Top 10",
        "Ranks 11-25",
        "Ranks 26-50"
    ]
)

# Generate recommendations

recommendations = generate_recommendations(
    filtered_df,
    selected_tier
)

if not recommendations.empty:

    st.subheader(
        f"Recommendations for {selected_tier}"
    )

    for _, row in recommendations.iterrows():

        with st.container(border=True):

            col1, col2 = st.columns([2, 3])

            with col1:
                st.markdown(
                    f"### {row['Feature']}"
                )

            with col2:
                st.markdown(
                    f"### {row['Recommendation']}"
                )

            st.caption(
                f"Target share: {row['Target Share']} | "
                f"Overall share: {row['Overall Share']} | "
                f"Share lift: {row['Share Lift']}"
            )

            st.caption(
                f"Unique songs in target group: "
                f"{row['Unique Songs']}"
            )

    # Detailed analysis

    st.markdown("---")

    st.subheader("Detailed Historical Comparison")

    comparison = get_feature_analysis(
        filtered_df,
        selected_tier
    )

    if not comparison.empty:

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

else:

    st.warning(
        "Insufficient data to generate recommendations."
    )

# ============================================================
# 16. FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:gray;">
        <p>Atlantic France Top 50 — Music Intelligence Project</p>
        <p>Data Science Internship Project | Unified Mentor</p>
        <p>Analytical associations do not establish causation
        or represent all French listeners.</p>
    </div>
    """,
    unsafe_allow_html=True
)