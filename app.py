"""
app.py
Streamlit app: upload a fashion image, find visually similar items.
Run with: streamlit run app.py
"""

import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
from PIL import Image

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "fashion_items"
TOP_K = 5

st.set_page_config(page_title="Fashion Recommender", layout="wide")
st.title("Fashion Recommender System")
st.caption("Upload a clothing image to find similar items")


# cache these so they don't reload every time the app reruns
@st.cache_resource
def load_model():
    return SentenceTransformer("clip-ViT-B-32")


@st.cache_resource
def load_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_collection(COLLECTION_NAME)


try:
    model = load_model()
    collection = load_collection()
except Exception as e:
    st.error("Could not load the database. Did you run ingest.py first?")
    st.exception(e)
    st.stop()


uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    query_image = Image.open(uploaded_file).convert("RGB")

    st.image(query_image, caption="Your uploaded image", width=200)

    with st.spinner("Searching for similar items..."):
        query_embedding = model.encode(query_image).tolist()

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=TOP_K
        )

    result_paths = results["ids"][0]
    result_distances = results["distances"][0]

    if len(result_paths) == 0:
        st.warning("No similar items found.")
    else:
        st.subheader(f"Top {len(result_paths)} similar items")
        columns = st.columns(len(result_paths))

        for col, path, distance in zip(columns, result_paths, result_distances):
            with col:
                similarity_score = 1 - distance
                st.image(path, use_container_width=True)
                st.caption(f"similarity: {similarity_score:.2f}")