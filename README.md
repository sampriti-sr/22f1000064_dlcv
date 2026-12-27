# Layered Representations from a Single Image

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USER/YOUR_REPO/blob/main/Layered_Representations_Colab.ipynb)

**Live demo:** _add your Streamlit / Hugging Face Space link here_ &nbsp;|&nbsp; **Dataset:** _add Kaggle link here_

Single RGB image -> depth-ordered stack of RGBA layers with semantic groups and (stretch) albedo/shading per layer.

## Run
```bash
pip install -r requirements.txt
python layerize.py photo.jpg -o out                 # models backend (Mask2Former + Depth Anything V2)
python layerize.py images/ -o out --max-layers 10   # whole folder
python layerize.py photo.jpg -o out --backend classical   # no-weights baseline (for ablation)
```
First run downloads ~150 MB of weights from Hugging Face. CPU works (~10-30 s/image); GPU is faster.

## Output per image (`out/<name>/`)
| file | meaning |
|---|---|
| `layer_XX_<name>.png` | RGBA layer. XX=00 is the farthest/bottom layer (fully opaque, occluded area inpainted) |
| `layer_XX_*_albedo.png`, `*_shading.png` | intrinsic split of that layer |
| `manifest.json` | name, semantic group, depth, near->far rank, area, filenames, recomposite PSNR |
| `recomposite.png` | layers composited back; should match input |
| `depth.png`, `preview.png`, `parallax.gif` | depth map, layer contact sheet, 2.5D parallax demo |

## Method
1. **Semantic grouping** - Mask2Former COCO panoptic -> instances mapped to people / animals / vehicles / furniture / objects; remaining "stuff" (sky, wall, grass...) is background.
2. **Depth** - Depth Anything V2 relative depth. Layer depth = median over its mask.
3. **Ordering** - layers sorted far -> near by median depth. Background stuff is split into `--stuff-planes` depth planes.
4. **Alpha** - hard partition masks, lightly feathered edges.
5. **Amodal fill** - the bottom layer's occluded pixels are inpainted (OpenCV Telea) so parallax shows no holes.
6. **Intrinsics** - Retinex-style: shading = bilateral-smoothed luminance, albedo = RGB / shading.
7. **Checks** - recomposite PSNR, parallax GIF.

## Known limitations (put these in your report)
- Only the bottom layer is inpainted; middle layers are visible-only, so large parallax exposes holes.
- Telea inpainting is blurry for big holes -> upgrade to LaMa / Stable Diffusion inpainting.
- Hard masks + 0.8 px feather -> halo on hair/fur; upgrade with a matting model (ViTMatte / RMBG) for the stretch.
- Depth order by median depth is wrong for objects that span a wide depth range (e.g. a table).
- Classical intrinsic split is heuristic, not physically accurate; compare against Marigold-IID.
- Only tested end-to-end here with the `classical` backend on a synthetic image; the `models` backend
  follows the standard `transformers` pipelines but you must run it on your machine and check it.

## Colab + Kaggle + hosting
- **Colab:** open `Layered_Representations_Colab.ipynb`, set `GITHUB_REPO` and `KAGGLE_URL` in cell 1, run all.
- **Streamlit locally:** `streamlit run app.py`
- **Streamlit Community Cloud:** push this folder to GitHub -> share.streamlit.io -> New app -> pick `app.py`.
  Free tier has ~1 GB RAM; torch + two models may not fit. If it crashes, use the `classical` backend there,
  or deploy to a **Hugging Face Space** (Streamlit SDK, 16 GB free CPU) instead.
