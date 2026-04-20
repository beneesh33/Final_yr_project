import streamlit as st
import pandas as pd
import numpy as np
import PyPDF2
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
import matplotlib.pyplot as plt
import community as community_louvain

st.set_page_config(layout="wide")
st.title("🚔 Smart Crime Intelligence Dashboard")

df = pd.read_csv(r"C:\Users\hp\Downloads\upgraded_crime_dataset_500.csv")
df["Date"] = pd.to_datetime(df["Date"])

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select Module",
    [
        "🏠 Overview",
        "🔍 Crime Linkage Network",
        "📊 Communities",
        "🎯 Suspect Analysis",
        "🔮 Risk Intelligence",
        "📈 Crime Analytics"
    ]
)

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

@st.cache_data
def compute_embeddings(texts):
    return model.encode(texts)

embeddings = compute_embeddings(df["Description"].tolist())
text_sim_matrix = cosine_similarity(embeddings)


if page == "🏠 Overview":

    st.subheader("Dataset Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Cases", len(df))
    col2.metric("Districts", df["District"].nunique())
    col3.metric("Crime Types", df["Crime_Type"].nunique())

    st.write("### Crime Type Distribution")
    fig, ax = plt.subplots(figsize=(8, 4))
    df["Crime_Type"].value_counts().plot(kind="bar", ax=ax)
    ax.set_ylabel("Number of Crimes")
    ax.set_title("Crime Type Distribution")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)


elif page == "🔍 Crime Linkage Network":

    st.subheader("Crime Linkage Network")

    threshold = st.slider("Similarity Threshold", 0.5, 0.95, 0.75)

    G = nx.Graph()

    for i in range(len(df)):
        G.add_node(df.loc[i, "Case_ID"])

    for i in range(len(df)):
        for j in range(i + 1, len(df)):
            score = 0.6 * text_sim_matrix[i][j]
            if score > threshold:
                G.add_edge(df.loc[i, "Case_ID"], df.loc[j, "Case_ID"])

    fig, ax = plt.subplots(figsize=(9, 5))
    pos = nx.spring_layout(G, seed=42)
    nx.draw(
        G,
        pos,
        ax=ax,
        node_size=35,
        width=0.5,
        with_labels=False
    )
    ax.set_title("Crime Linkage Network Graph")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)


elif page == "📊 Communities":

    st.subheader("Community Detection")

    G = nx.Graph()

    for i in range(len(df)):
        G.add_node(df.loc[i, "Case_ID"])

    for i in range(len(df)):
        for j in range(i + 1, len(df)):
            if text_sim_matrix[i][j] > 0.75:
                G.add_edge(df.loc[i, "Case_ID"], df.loc[j, "Case_ID"])

    if len(G.edges()) > 0:
        partition = community_louvain.best_partition(G)
        df["Community"] = df["Case_ID"].map(partition)
        st.dataframe(
            df[["Case_ID", "Community"]].sort_values("Community"),
            use_container_width=True
        )
    else:
        st.warning("No communities detected at the current similarity level.")


elif page == "🎯 Suspect Analysis":

    st.subheader("Suspect Probability Ranking")

    input_type = st.radio(
        "Choose Input Method",
        ["Type Crime Description", "Upload Crime File"]
    )

    new_case_text = ""

    if input_type == "Type Crime Description":
        new_case_text = st.text_area(
            "Enter Crime Description",
            height=200
        )
    else:
        uploaded_file = st.file_uploader(
            "Upload Crime File",
            type=["txt", "pdf"]
        )

        if uploaded_file is not None:
            if uploaded_file.type == "text/plain":
                new_case_text = str(uploaded_file.read(), "utf-8")

            elif uploaded_file.type == "application/pdf":
                pdf_reader = PyPDF2.PdfReader(uploaded_file)
                text = ""
                for page in pdf_reader.pages:
                    extracted = page.extract_text()
                    if extracted:
                        text += extracted
                new_case_text = text

            st.write("### Extracted Crime Description")
            st.write(new_case_text)

    if st.button("Analyze Case") and new_case_text != "":
        new_embedding = model.encode([new_case_text])
        similarities = cosine_similarity(new_embedding, embeddings)[0]
        df["Similarity"] = similarities

        top_matches = df.sort_values("Similarity", ascending=False).head(5)
        suspect_scores = top_matches.groupby("Suspect")["Similarity"].mean()

        st.write("### Top Similar Cases")
        st.dataframe(
            top_matches[["Case_ID", "Similarity", "Suspect"]],
            use_container_width=True
        )

        st.write("### Suspect Ranking")
        st.dataframe(
            suspect_scores.sort_values(ascending=False).reset_index(),
            use_container_width=True
        )


elif page == "🔮 Risk Intelligence":

    st.subheader("District Crime Risk")

    recent_cutoff = df["Date"].max() - pd.Timedelta(days=180)
    df["Recent"] = df["Date"] >= recent_cutoff

    district_freq = df.groupby("District").size()
    recent_freq = df[df["Recent"]].groupby("District").size()

    risk_df = pd.DataFrame({
        "Total_Crimes": district_freq,
        "Recent_Crimes": recent_freq
    }).fillna(0)

    risk_df["Risk_Score"] = (
        0.6 * risk_df["Recent_Crimes"] +
        0.4 * risk_df["Total_Crimes"]
    )

    risk_df = risk_df.sort_values("Risk_Score", ascending=False)

    st.dataframe(risk_df, use_container_width=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    risk_df["Risk_Score"].plot(kind="bar", ax=ax)
    ax.set_title("District Risk Score")
    ax.set_ylabel("Risk Score")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)


elif page == "📈 Crime Analytics":

    st.subheader("Peak Crime Hours")

    df["Hour"] = df["Time"].str.split(":").str[0].astype(int)
    hour_counts = df.groupby("Hour").size()

    fig, ax = plt.subplots(figsize=(8, 4))
    hour_counts.plot(kind="line", marker="o", ax=ax)
    ax.set_xlabel("Hour")
    ax.set_ylabel("Number of Crimes")
    ax.set_title("Crime by Hour")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

    st.subheader("Location Type Distribution")

    location_counts = df["Location_Type"].value_counts()

    fig2, ax2 = plt.subplots(figsize=(8, 4))
    location_counts.plot(kind="bar", ax=ax2)
    ax2.set_title("Crime by Location Type")
    ax2.set_ylabel("Count")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    st.pyplot(fig2, use_container_width=True)