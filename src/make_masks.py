"""
Helper (run once before step 4): find the bird in each image.

Uses a pre-trained segmentation model (Mask R-CNN, trained on the COCO photo
dataset, which has a 'bird' class) to draw the outline of the bird.
This is only a tool to locate the bird. It is not part of the evidence.

Saves one mask per image to data/masks/ (True = bird pixel, 224x224)
and a picture to check the masks: results/masks_check.png

Run (from the project folder):  python -m src.make_masks
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights

from src.common import RESULTS, image_paths, short_name, load_image

MASK_DIR = Path("data/masks")
MASK_DIR.mkdir(parents=True, exist_ok=True)
BIRD = 16                                   # class number of 'bird' in COCO

segmenter = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT).eval()

fig, axes = plt.subplots(1, 5, figsize=(18, 4))
for ax, path in zip(axes, image_paths()):
    img = load_image(path)                  # same 224x224 view as the classifier gets
    x = torch.from_numpy(img).permute(2, 0, 1).float() / 255

    with torch.no_grad():
        result = segmenter([x])[0]

    best_bird = (result["labels"] == BIRD).nonzero()[0, 0]          # highest-scoring bird
    mask = (result["masks"][best_bird, 0] > 0.5).numpy()
    np.save(MASK_DIR / f"{path.stem}.npy", mask)

    print(f"{short_name(path):20s} bird found, covers {mask.mean():.0%} of the image")
    ax.imshow(img)
    ax.contour(mask, levels=[0.5], colors="yellow", linewidths=2)
    ax.set_title(short_name(path))
    ax.axis("off")

plt.suptitle("Bird masks (yellow outline)", y=1.03)
plt.tight_layout()
plt.savefig(RESULTS / "masks_check.png")
print(f"\nSaved masks in {MASK_DIR}/ and a check picture: {RESULTS / 'masks_check.png'}")
