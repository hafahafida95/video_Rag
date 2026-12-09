
"""SigLIP2 (via OpenCLIP) — chargement du modèle et vectorisation des images et des textes.

SigLIP2 place images et textes dans le même espace : on peut chercher une frame
avec une phrase ou avec une image.
"""

from functools import lru_cache

import open_clip
import torch
from PIL import Image


# Modèle SigLIP2 : ViT-B/16, images 224x224, poids entraînés sur WebLI
SIGLIP_MODEL = "ViT-B-16-SigLIP2"
SIGLIP_PRETRAINED = "webli"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache
def load_siglip_model():
    """Retourne (modèle, prétraitement des images, tokenizer du texte)."""

    model, _, preprocess = open_clip.create_model_and_transforms(
        SIGLIP_MODEL,
        pretrained=SIGLIP_PRETRAINED,
        device=DEVICE
    )

    model.eval()

    return model, preprocess, open_clip.get_tokenizer(SIGLIP_MODEL)


@torch.inference_mode()
def embed_images(imgs: list[Image.Image]) -> list[list[float]]:
    """Plusieurs images -> leurs vecteurs, calculés en un seul passage (un lot)."""

    if not imgs:
        return []

    model, preprocess, _ = load_siglip_model()

    # SigLIP2 attend des images RGB, redimensionnées en 224x224 par preprocess
    lot = torch.stack(
        [preprocess(img.convert("RGB")) for img in imgs]
    ).to(DEVICE)

    features = model.encode_image(lot)

    features /= features.norm(dim=-1, keepdim=True)

    return features.cpu().tolist()


def embed_image(img: Image.Image) -> list[float]:
    return embed_images([img])[0]


@torch.inference_mode()
def embed_text(text: str) -> list[float]:
    model, _, tokenizer = load_siglip_model()

    # Le tokenizer SigLIP2 met en minuscules et tronque à 64 tokens
    features = model.encode_text(
        tokenizer([text.strip()]).to(DEVICE)
    )

    features /= features.norm(dim=-1, keepdim=True)

    return features[0].cpu().tolist()
