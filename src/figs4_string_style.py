from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import requests
from PIL import Image, ImageOps

from figs4_string_ppi_all_tissues import (
    STRING_SCORE_THRESHOLD,
    TISSUES,
    extract_tissue_genes,
    load_gsea_cache,
    patch_numpy_pickle_aliases,
)


STRING_IMAGE_DIR = Path("STRING_images")
OUT_PREFIX = "Figure_S4_STRING_PPI_All_Tissues_STRING_style_new"


def canonical_tissue_label(tissue):
    if tissue == "intestine":
        return "Intestine"
    if tissue == "colon":
        return "Colon"
    if tissue == "heart":
        return "Heart"
    if tissue == "lung":
        return "Lung"
    if tissue == "liver":
        return "Liver"
    if tissue == "kidney":
        return "Kidney"
    return tissue


def download_string_image(genes, tissue, species=10090, score_threshold=STRING_SCORE_THRESHOLD):
    STRING_IMAGE_DIR.mkdir(exist_ok=True)
    out_path = STRING_IMAGE_DIR / f"string_image_{tissue}_FigS4_new.png"
    if out_path.exists() and out_path.stat().st_size > 5000:
        return out_path

    if len(genes) < 2:
        return None

    url = "https://string-db.org/api/image/network"
    params = {
        "identifiers": "%0d".join(genes),
        "species": species,
        "required_score": score_threshold,
        "network_flavor": "confidence",
        "caller_identity": "sleep-deprivation-proteomics"
    }
    response = requests.post(url, data=params, timeout=120)
    response.raise_for_status()

    image = Image.open(BytesIO(response.content)).convert("RGB")
    image.save(out_path)
    return out_path


def crop_string_whitespace(image):
    # STRING images often have generous white margins; crop only the outside whitespace.
    inverted = ImageOps.invert(image.convert("RGB"))
    bbox = inverted.getbbox()
    if bbox:
        image = image.crop(bbox)
    return image


def build_string_images():
    patch_numpy_pickle_aliases()
    image_paths = {}
    for tissue in TISSUES:
        print(f"Downloading STRING image for {tissue} ...")
        temporal_results = load_gsea_cache(tissue)
        genes, _ = extract_tissue_genes(temporal_results)
        image_paths[tissue] = download_string_image(genes, tissue)
    return image_paths


def plot_string_image_grid(image_paths, out_prefix=OUT_PREFIX):
    plt.rcParams["font.sans-serif"] = ["Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(3, 3, figsize=(18, 13.5), dpi=300)
    for idx, (ax, tissue) in enumerate(zip(axes.flat, TISSUES)):
        ax.axis("off")
        label = f"{chr(65 + idx)}: {canonical_tissue_label(tissue)}"
        ax.set_title(label, loc="left", fontsize=14, fontweight="bold", pad=8)

        path = image_paths.get(tissue)
        if path is None or not Path(path).exists():
            ax.text(0.5, 0.5, "STRING image unavailable", ha="center", va="center", fontsize=12)
            continue

        image = Image.open(path).convert("RGB")
        image = crop_string_whitespace(image)
        ax.imshow(image)

    fig.suptitle(
        "Supplementary Figure 4 | Tissue-specific STRING PPI networks",
        fontsize=20,
        fontweight="bold",
        y=0.995
    )
    fig.text(
        0.5, 0.025,
        f"STRING native network images generated from tissue-specific leading-edge genes; required score >= {STRING_SCORE_THRESHOLD}.",
        ha="center",
        fontsize=10
    )
    fig.subplots_adjust(top=0.93, bottom=0.06, left=0.02, right=0.98, hspace=0.28, wspace=0.08)
    fig.savefig(f"{out_prefix}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out_prefix}.pdf", dpi=300, bbox_inches="tight")
    print(f"Saved {out_prefix}.png/.pdf")


if __name__ == "__main__":
    paths = build_string_images()
    plot_string_image_grid(paths)
