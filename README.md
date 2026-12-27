# Layered Representations from a Single Image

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
