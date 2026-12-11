"""Encode preregistered prompt pairs and check against archived article photos."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
CONCEPTS = {
    "lightness": (
        ("a catalog photo of a light-colored garment", "a garment in a pale shade", "a light-toned piece of clothing"),
        ("a catalog photo of a dark-colored garment", "a garment in a deep dark shade", "a dark-toned piece of clothing"),
    ),
    "pattern": (
        ("a catalog photo of a patterned garment", "clothing with a visible repeating print", "a piece of clothing with a graphic pattern"),
        ("a catalog photo of a solid-color garment", "clothing with no print or pattern", "plain unpatterned clothing"),
    ),
    "presentation": (
        ("a catalog photo of a person wearing a garment", "a studio photo of clothing worn by a human model", "a product photo of a garment on a person"),
        ("a catalog photo of a garment laid flat", "a studio photo of clothing by itself without a model", "a flat-lay product photo of clothing"),
    ),
}


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


@torch.inference_mode()
def run(model_path, output):
    torch.set_num_threads(6)
    model = CLIPModel.from_pretrained(model_path, local_files_only=True).eval()
    tokenizer = CLIPTokenizerFast.from_pretrained(model_path, local_files_only=True)
    processor = CLIPImageProcessor.from_pretrained(model_path, local_files_only=True)
    prompts = [prompt for endpoints in CONCEPTS.values() for endpoint in endpoints for prompt in endpoint]
    tokens = tokenizer(prompts, padding=True, return_tensors="pt")
    encoded = unit(model.text_projection(model.text_model(**tokens).pooler_output).numpy())
    endpoints = unit(encoded.reshape(len(CONCEPTS), 2, 3, -1).mean(axis=2))
    directions = unit(endpoints[:, 0] - endpoints[:, 1])

    folder = ROOT / "data/embeddings"
    ids = (folder / "fashionclip_ids.txt").read_text().splitlines()
    lookup = {article: i for i, article in enumerate(ids)}
    archive = np.load(folder / "fashionclip.npy", mmap_mode="r")
    photos = [p for p in sorted((ROOT / "data/rq1_images").glob("*.jpg")) if p.stem in lookup]
    overlap, nearest, samples = [], [], []
    for first in range(0, len(photos), 12):
        group = photos[first:first + 12]
        with_images = []
        for p in group:
            with Image.open(p) as im:
                with_images.append(im.convert("RGB"))
        batch = processor(images=with_images, return_tensors="pt")
        generated = unit(model.visual_projection(model.vision_model(**batch).pooler_output).numpy())
        cached = unit(archive[[lookup[p.stem] for p in group]])
        similarities = generated @ cached.T
        overlap.extend(similarities.diagonal())
        nearest.extend(similarities.argmax(axis=1) == np.arange(len(group)))
        samples.extend(p.stem for p in group)
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / "concept_axes.npz", names=np.array(list(CONCEPTS)), directions=directions,
             prompts=np.array(prompts), image_check_id=np.array(samples),
             image_self_cosine=overlap, image_nearest_in_batch=nearest)
    if overlap:
        print(f"{len(overlap)} archived photos checked. Median same-image cosine {np.median(overlap):.4f}, "
              f"minimum {np.min(overlap):.4f}, nearest in batch {sum(nearest)}/{len(nearest)}")
        if np.median(overlap) < 0.9:
            raise ValueError("Archived image space does not match the downloaded checkpoint closely")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.model, args.output)
