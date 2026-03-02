import streamlit as st
import torch
import clip
import faiss
import json
from PIL import Image
from pathlib import Path
import math
import platform
import subprocess

# ---------------- CONFIG ----------------
def load_config():
    cfg = {}
    with open(".config") as f:
        for line in f:
            if "=" in line:
                k, v = line.strip().split("=", 1)
                cfg[k] = v

    root_dirs = [Path(p.strip()) for p in cfg["ROOT_DIRS"].split(",")]

    return {
        "ROOT_DIRS": root_dirs,
        "INDEX_FILE": cfg["INDEX_FILE"],
        "PATHS_FILE": cfg["PATHS_FILE"]
    }


cfg = load_config()
INDEX_FILE = Path(cfg["INDEX_FILE"])
PATHS_FILE = Path(cfg["PATHS_FILE"])

# ---------------- UTILITIES ----------------
def reveal_in_file_manager(path):
    path = Path(path).resolve()
    system = platform.system()

    if system == "Windows":
        subprocess.run(["explorer", "/select,", str(path)])
    elif system == "Darwin":  # macOS
        subprocess.run(["open", "-R", str(path)])
    else:  # Linux
        subprocess.run(["xdg-open", str(path.parent)])


# ---------------- LOAD MODELS ----------------
@st.cache_resource
def load_clip():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-L/14", device=device)
    return model, preprocess, device


@st.cache_resource
def load_index():
    index = faiss.read_index(str(INDEX_FILE))
    with open(PATHS_FILE) as f:
        paths = json.load(f)
    return index, paths


model, preprocess, device = load_clip()
index, paths = load_index()

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Image Search",
    layout="wide",
)

st.title("AI Image Search")
st.caption("Search your local images using natural language")

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.header("Search Controls")

    query = st.text_input(
        "Search query",
        placeholder="e.g. a boy playing football"
    )

    min_score, max_score = st.slider(
        "Similarity score range",
        0.0, 1.0,
        (0.22, 0.40),
        0.01
    )

    top_k = st.slider("Top-K results", 5, 100, 30)
    show_all = st.checkbox("Show all above threshold", value=False)

    grid_size = st.slider("Grid size", 3, 8, 5)

# ---------------- SEARCH ----------------
if query:
    text = clip.tokenize([query]).to(device)

    with torch.no_grad():
        text_emb = model.encode_text(text)
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)

    search_k = len(paths) if show_all else top_k
    scores, indices = index.search(text_emb.cpu().numpy(), search_k)

    results = [
        (paths[idx], float(score))
        for score, idx in zip(scores[0], indices[0])
        if min_score <= score <= max_score
    ]

    st.subheader(f"Results ({len(results)})")

    if not results:
        st.warning("No images match the selected criteria.")
    else:
        rows = math.ceil(len(results) / grid_size)

        for r in range(rows):
            cols = st.columns(grid_size)
            for c in range(grid_size):
                i = r * grid_size + c
                if i >= len(results):
                    break

                img_path, score = results[i]
                image = Image.open(img_path)
                file_name = Path(img_path).name


                with cols[c]:
                    st.image(image, use_container_width=True)

                    def shorten(name, max_len=30):
                        return name if len(name) <= max_len else name[:max_len] + "…"
                    
                    # File name (clean, readable)
                    st.markdown(f"**{shorten(file_name)}**")
                    st.markdown(f"**Score:** `{score:.3f}`")

                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button(" Preview", key=f"preview_{i}"):
                            st.session_state["full_image"] = img_path
                    with b2:
                        if st.button(" Folder", key=f"folder_{i}"):
                            reveal_in_file_manager(img_path)

# ---------------- FULL IMAGE PREVIEW ----------------
if "full_image" in st.session_state:
    st.divider()
    st.subheader("Full Image Preview")

    full_img_path = st.session_state["full_image"]
    full_img = Image.open(full_img_path)

    st.image(full_img, use_container_width=True)
    st.caption(f"{full_img_path}")
    st.caption(f"Resolution: {full_img.size[0]} × {full_img.size[1]}")

    if st.button("Close preview"):
        del st.session_state["full_image"]
