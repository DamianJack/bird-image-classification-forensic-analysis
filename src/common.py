"""
Shared helpers used by step1 and step2.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from waterbirds_model import load_model

IMAGE_DIR = Path("data/images")
RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)
plt.rcParams["savefig.bbox"] = "tight"      # saved figures include the title

# True class of each customer image (from the species: terns, gulls, albatrosses, pelicans = waterbirds)
TRUE_CLASS = {
    "Cape_May_Warbler": "landbird",
    "Common_Tern": "waterbird",
    "Slaty_Backed_Gull": "waterbird",
    "Sooty_Albatross": "waterbird",
    "White_Pelican": "waterbird",
}

# Background of each customer image (from looking at the photo)
BACKGROUND = {
    "Cape_May_Warbler": "land",
    "Common_Tern": "water",
    "Slaty_Backed_Gull": "land",
    "Sooty_Albatross": "land",
    "White_Pelican": "water",
}

# The model
model = load_model("waterbirds_erm_resnet18_biased.pt", torch.device("cpu"))

# Preprocessing: resize + crop to 224x224, then normalise like the checkpoint says
resize_crop = transforms.Compose([transforms.Resize((256, 256)), transforms.CenterCrop(224)])
to_input = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def image_paths():
    return sorted(IMAGE_DIR.glob("*.jpg"))


def short_name(path):
    """'Common_Tern_0067_149540.jpg' -> 'Common_Tern'"""
    return Path(path).stem.rsplit("_", 2)[0]


def load_image(path):
    """The image as the model sees it: 224x224 numpy array."""
    return np.array(resize_crop(Image.open(path).convert("RGB")))


def ask_model(img):
    """Probability that the image shows a WATERBIRD (0..1)."""
    x = to_input(Image.fromarray(img)).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    return probs[1].item()


def answer(p_water):
    """Readable answer, e.g. 'waterbird (99%)'."""
    if p_water > 0.5:
        return f"waterbird ({p_water:.0%})"
    return f"landbird ({1 - p_water:.0%})"

