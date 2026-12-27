"""Streamlit demo: upload an image -> layered RGBA stack. Run: streamlit run app.py"""
import io, json, os, sys, tempfile, zipfile
from argparse import Namespace

import streamlit as st
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
import layerize  # noqa: E402

st.set_page_config(page_title="Layered Representations", layout="wide")
st.title("Layered Representations from a Single Image")
st.caption("Semantic grouping + depth order + albedo/shading, as RGBA layers.")

with st.sidebar:
    backend = st.radio("Backend", ["models", "classical"],
                       help="models = Mask2Former + Depth Anything V2 (downloads weights). classical = no weights, baseline.")
    max_layers = st.slider("Max layers", 3, 12, 8)
    planes = st.slider("Background depth planes", 1, 4, 2)
    intrinsic = st.checkbox("Albedo / shading per layer", True)
    gif = st.checkbox("Parallax GIF", True)

up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])
if up and st.button("Generate layers", type="primary"):
    work = tempfile.mkdtemp()
    src = os.path.join(work, "input.png")
    Image.open(up).convert("RGB").save(src)
    args = Namespace(backend=backend, seg_model="facebook/mask2former-swin-tiny-coco-panoptic",
                     depth_model="depth-anything/Depth-Anything-V2-Small-hf", max_layers=max_layers,
                     stuff_planes=planes, max_side=1024, intrinsic=intrinsic, no_gif=not gif)
    with st.spinner("Segmenting, estimating depth, building layers..."):
        layerize.process(src, os.path.join(work, "out"), args)
    out = os.path.join(work, "out", "input")
    man = json.load(open(os.path.join(out, "manifest.json")))

    c1, c2, c3 = st.columns(3)
    c1.image(src, caption="Input")
    c2.image(os.path.join(out, "recomposite.png"), caption=f"Recomposite ({man['recomposite_psnr_db']} dB PSNR)")
    c3.image(os.path.join(out, "depth.png"), caption="Depth (white = near)")
    if gif:
        st.image(os.path.join(out, "parallax.gif"), caption="Parallax (layers shifted by depth)")
    st.image(os.path.join(out, "preview.png"), caption="Layers, bottom (far) to top (near)")
    st.dataframe([{k: l[k] for k in ("index", "name", "group", "rank_near_to_far", "median_depth", "area_frac")}
                  for l in man["layers"]])

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for f in os.listdir(out):
            z.write(os.path.join(out, f), f)
    st.download_button("Download all layers (.zip)", buf.getvalue(), "layers.zip", "application/zip")
