import streamlit as st
import pandas as pd
import numpy as np
import PyPDF2
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
import matplotlib.pyplot as plt
import community as community_louvain

# -------------------- PAGE CONFIG --------------------
st.set_page_config(layout="wide")
st.title("🚔 Smart Crime Intelligence Dashboard")

# -------------------- LOAD DATA --------------------
df = pd.read_csv("crime_dataset.csv")
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# -------------------- SIDEBAR --------------------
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

# -------------------- MODEL --------------------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

@st.cache_data
def compute_embeddings(texts):
    return model.encode(texts)

@st.cache_data
def compute_similarity(embeddings):
    return cosine_similarity(embeddings)

# -------------------- COMPUTE EMBEDDINGS --------------------
try:
    embeddings = compute_embeddings(df["Description"].astype(str).tolist())
    text_sim_matrix = compute_similarity(embeddings)
except Exception as e:
    st.error(f"Error loading data or embeddings: {e}")
    st.stop()

# -------------------- GRAPH BUILDER --------------------
def build_graph(threshold, top_k=10):
    G = nx.Graph()

    if "Case_ID" not in df.columns:
        return G

    for i in range(len(df)):
        G.add_node(df.loc[i, "Case_ID"])

    for i in range(len(df)):
        similar_indices = np.argsort(text_sim_matrix[i])[-top_k:]
        for j in similar_indices:
            if i != j:
                score = (
                    0.7 * text_sim_matrix[i][j]
                    + 0.15 * (df.loc[i, "District"] == df.loc[j, "District"])
                    + 0.15 * (df.loc[i, "Crime_Type"] == df.loc[j, "Crime_Type"])
                )
                if score > threshold:
                    G.add_edge(df.loc[i, "Case_ID"], df.loc[j, "Case_ID"])

    return G

# -------------------- PAGES --------------------
if page == "🏠 Overview":

    st.subheader("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Cases", len(df))
    col2.metric("Unique Suspects", df["Suspect"].nunique() if "Suspect" in df.columns else 0)
    col3.metric("Crime Types", df["Crime_Type"].nunique() if "Crime_Type" in df.columns else 0)
    col4.metric("Linkage Groups", df["True_Linkage_Group"].nunique() if "True_Linkage_Group" in df.columns else 0)

    if "Crime_Type" in df.columns:
        st.write("### Crime Type Distribution")
        fig, ax = plt.subplots()
        df["Crime_Type"].value_counts().plot(kind="bar", ax=ax)
        plt.xticks(rotation=45)
        st.pyplot(fig, use_container_width=True)

elif page == "🔍 Crime Linkage Network":

    st.subheader("Crime Linkage Network")

    threshold = st.slider("Similarity Threshold", 0.5, 0.95, 0.75)
    G = build_graph(threshold)

    fig, ax = plt.subplots(figsize=(9, 5))
    pos = nx.spring_layout(G, seed=42)

    if len(G.edges()) > 0:
        partition = community_louvain.best_partition(G)
        colors = [partition.get(node) for node in G.nodes()]

        nx.draw(
            G,
            pos,
            node_color=colors,
            cmap=plt.cm.viridis,
            node_size=40,
            with_labels=False
        )
    else:
        nx.draw(G, pos, node_size=40)

    ax.set_title("Crime Linkage Network Graph")
    st.pyplot(fig, use_container_width=True)

elif page == "📊 Communities":

    st.subheader("Community Detection")

    threshold = st.slider("Community Threshold", 0.6, 0.9, 0.75)
    G = build_graph(threshold)

    if len(G.edges()) > 0:
        partition = community_louvain.best_partition(G)
        df["Community"] = df["Case_ID"].map(partition)

        st.dataframe(
            df[["Case_ID", "Community"]].sort_values("Community"),
            use_container_width=True
        )
    else:
        st.warning("No communities detected")

elif page == "🎯 Suspect Analysis":

    st.subheader("Suspect Probability Ranking")

    input_type = st.radio(
        "Choose Input Method",
        ["Type Crime Description", "Upload Crime File"]
    )

    new_case_text = ""

    if input_type == "Type Crime Description":
        new_case_text = st.text_area("Enter Crime Description", height=200)

    else:
        uploaded_file = st.file_uploader("Upload Crime File", type=["txt", "pdf"])

        if uploaded_file is not None:
            if uploaded_file.type == "text/plain":
                new_case_text = str(uploaded_file.read(), "utf-8")

            elif uploaded_file.type == "application/pdf":
                pdf_reader = PyPDF2.PdfReader(uploaded_file)
                for page in pdf_reader.pages:
                    text = page.extract_text()
                    if text:
                        new_case_text += text

            st.write("### Extracted Text")
            st.write(new_case_text)

    top_k = st.slider("Top Similar Cases", 3, 10, 5)

    if st.button("Analyze Case") and new_case_text != "":

        new_embedding = model.encode([new_case_text])
        similarities = cosine_similarity(new_embedding, embeddings)[0]
        df["Similarity"] = similarities

        top_matches = df.sort_values("Similarity", ascending=False).head(top_k)
        suspect_scores = top_matches.groupby("Suspect")["Similarity"].mean()

        st.write("### Top Similar Cases")
        st.dataframe(top_matches[["Case_ID", "Similarity", "Suspect"]])

        st.write("### Top Case Description")
        st.write(top_matches.iloc[0]["Description"])

        st.write("### Suspect Ranking")
        st.dataframe(suspect_scores.sort_values(ascending=False).reset_index())

        st.bar_chart(suspect_scores.sort_values(ascending=False))

elif page == "🔮 Risk Intelligence":

    st.subheader("District Crime Risk")

    recent_cutoff = df["Date"].max() - pd.Timedelta(days=180)
    df["Recent"] = df["Date"] >= recent_cutoff

    district_freq = df.groupby("District").size()
    recent_freq = df[df["Recent"]].groupby("District").size()

    risk_df = pd.DataFrame({
        "Total": district_freq,
        "Recent": recent_freq
    }).fillna(0)

    risk_df["Risk_Score"] = (
        0.6 * risk_df["Recent"] +
        0.4 * risk_df["Total"]
    )

    risk_df = risk_df.sort_values("Risk_Score", ascending=False)

    st.dataframe(risk_df)
    st.bar_chart(risk_df["Risk_Score"])

elif page == "📈 Crime Analytics":

    st.subheader("Crime by Hour")

    if "Time" in df.columns:
        df["Hour"] = df["Time"].astype(str).str.split(":").str[0].astype(int)
    else:
        df["Hour"] = 0

    hour_counts = df.groupby("Hour").size()
    st.line_chart(hour_counts)

    st.subheader("Location Distribution")

    if "Location_Type" in df.columns:
        st.bar_chart(df["Location_Type"].value_counts())
