from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from visual_search_engine.config import Settings
from visual_search_engine.ranking import reciprocal_rank_fusion
from visual_search_engine.search import VisualSearchEngine


st.set_page_config(page_title="Visual Search Engine", page_icon="search", layout="wide")


@st.cache_resource(show_spinner=False)
def load_engine(index_dir: str, device: str | None) -> VisualSearchEngine:
    return VisualSearchEngine(index_dir=Path(index_dir), device=device or None)


def render_result(item, score: float) -> None:
    st.image(item.image_path, use_container_width=True)
    st.caption(f"{score:.3f} similarity")
    st.markdown(f"**{item.title}**")
    details = " | ".join(value for value in [item.brand, item.category, item.price] if value)
    if details:
        st.write(details)
    if item.url:
        st.link_button("View item", item.url, use_container_width=True)


settings = Settings.from_env()

st.title("Visual Search Engine")
st.write("Upload apparel or describe a product to retrieve visually similar fashion catalog items.")

with st.sidebar:
    st.header("Search")
    index_dir = st.text_input("Index directory", value=str(settings.index_dir))
    device = st.selectbox("Device", ["auto", "cpu", "cuda", "mps"], index=0)
    top_k = st.slider("Results", min_value=4, max_value=24, value=8, step=4)
    use_objects = st.toggle("Object-level search", value=False)
    st.divider()
    st.caption("Build an index first with `python -m visual_search_engine.indexer`.")

mode = st.tabs(["Image search", "Text search"])

try:
    engine = load_engine(index_dir, None if device == "auto" else device)
except Exception as exc:
    st.warning(f"Index not ready: {exc}")
    st.stop()

with mode[0]:
    uploaded = st.file_uploader("Upload an outfit or product image", type=["jpg", "jpeg", "png", "webp"])
    if uploaded:
        query_image = Image.open(uploaded).convert("RGB")
        left, right = st.columns([1, 2])
        with left:
            st.image(query_image, caption="Query", use_container_width=True)
        with right:
            with st.spinner("Searching visual catalog..."):
                if use_objects:
                    object_entries = engine.search_objects(query_image, top_k=top_k)
                    groups = [entry["results"] for entry in object_entries]
                    results = reciprocal_rank_fusion(groups, top_k=top_k) if groups else []
                else:
                    object_entries = []
                    results = engine.search_image(query_image, top_k=top_k)

            if object_entries:
                st.subheader("Detected objects")
                crop_cols = st.columns(min(4, len(object_entries)))
                for col, entry in zip(crop_cols, object_entries, strict=False):
                    detection = entry["detection"]
                    col.image(entry["crop"], caption=f"{detection.label} {detection.score:.2f}")

            st.subheader("Similar apparel")
            cols = st.columns(4)
            for idx, (item, score) in enumerate(results):
                with cols[idx % 4]:
                    render_result(item, score)

with mode[1]:
    text_query = st.text_input("Describe an item", placeholder="black leather ankle boots")
    if text_query:
        with st.spinner("Searching text-to-image index..."):
            results = engine.search_text(text_query, top_k=top_k)
        cols = st.columns(4)
        for idx, (item, score) in enumerate(results):
            with cols[idx % 4]:
                render_result(item, score)
