"""
STEP 4: Controlled experiments - change ONE thing and see if the answer changes.

Test 1 (H1): remove the bird             -> if H1 is true, the answer stays the same
Test 2 (H1): put the bird on water/land  -> if H1 is true, the answer follows the background
Test 3 (H3): change bird brightness/lightness -> check whether bird colour changes predictions
Test 4 (H4): resize the image differently-> if H4 is true, the predictions change

The bird outlines (masks) were made once with a pre-trained segmentation model
and are stored in data/masks/ (True = bird pixel).

Run (from the project folder):  python -m src.step4_experiments
"""
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torchvision import transforms

from src.common import RESULTS, TRUE_CLASS, image_paths, short_name, load_image, ask_model, answer

# ---------------------------------------------------------------------------
# Load the 5 images and their bird masks
# ---------------------------------------------------------------------------
paths = image_paths()
names = [short_name(p) for p in paths]
images = [load_image(p) for p in paths]
masks = [np.load(Path("data/masks") / f"{p.stem}.npy") for p in paths]


def remove_bird(img, mask):
    """Erase the bird and fill the hole with the surrounding background."""
    hole = cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)) * 255
    return cv2.inpaint(img, hole, 15, cv2.INPAINT_TELEA)


def paste_bird(img, mask, background):
    """Put the bird onto another background."""
    return np.where(mask[..., None], img, background)


def brighter(img, mask, factor=2):
    """Make only the bird pixels brighter."""
    out = img.astype(float)
    out[mask] = np.clip(out[mask] * factor, 0, 255)
    return out.astype(np.uint8)


def shift_bird_lightness(img, mask, target_mean):
    """Shift the bird mask's mean Lab lightness while retaining its a/b channels."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    lightness = lab[:, :, 0]
    lightness[mask] = np.clip(
        lightness[mask] + target_mean - float(lightness[mask].mean()), 0, 255
    )
    return cv2.cvtColor(np.rint(lab).astype(np.uint8), cv2.COLOR_LAB2RGB)


def grayscale_bird(img, mask):
    """Remove bird chroma while keeping its per-pixel grayscale luminance."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    out = img.copy()
    out[mask] = np.repeat(gray[mask, None], 3, axis=1)
    return out


# ===========================================================================
# Test 1 (H1): remove the bird
# ===========================================================================
print("=== Test 1: remove the bird ===")
fig, axes = plt.subplots(2, 5, figsize=(18, 8.5))

for i in range(5):
    empty = remove_bird(images[i], masks[i])
    p_with, p_without = ask_model(images[i]), ask_model(empty)
    same = (p_with > 0.5) == (p_without > 0.5)
    print(f"  {names[i]:20s} with bird: {answer(p_with):17s} without bird: {answer(p_without):17s} "
          f"same answer: {'yes' if same else 'no'}")

    axes[0, i].imshow(images[i])
    axes[0, i].set_title(f"{names[i]}\nwith bird: {answer(p_with)}")
    axes[1, i].imshow(empty)
    axes[1, i].set_title(f"bird removed: {answer(p_without)}", color="darkred")

for ax in axes.ravel():
    ax.axis("off")
plt.suptitle("Test 1: does the model give the same answer without the bird?", y=1.02)
plt.tight_layout(h_pad=3)
plt.savefig(RESULTS / "step4_test1_remove_bird.png")

# ===========================================================================
# Test 2 (H1): same bird on land and on water
# ===========================================================================
print("\n=== Test 2: same bird on land vs. on water ===")
water = remove_bird(images[names.index("White_Pelican")], masks[names.index("White_Pelican")])     # empty lake
land = remove_bird(images[names.index("Sooty_Albatross")], masks[names.index("Sooty_Albatross")])  # empty nest

on_land = [ask_model(paste_bird(images[i], masks[i], land)) for i in range(5)]
on_water = [ask_model(paste_bird(images[i], masks[i], water)) for i in range(5)]
for i in range(5):
    print(f"  {names[i]:20s} on land: {answer(on_land[i]):17s} on water: {answer(on_water[i])}")

# Pictures: every bird on land (top) and on water (bottom)
fig, axes = plt.subplots(2, 5, figsize=(18, 8.5))
for i in range(5):
    axes[0, i].imshow(paste_bird(images[i], masks[i], land))
    axes[0, i].set_title(f"{names[i]}\non LAND: {answer(on_land[i])}")
    axes[1, i].imshow(paste_bird(images[i], masks[i], water))
    axes[1, i].set_title(f"on WATER: {answer(on_water[i])}")
for ax in axes.ravel():
    ax.axis("off")
plt.suptitle("Test 2: same bird, only the background changes", y=1.02)
plt.tight_layout(h_pad=3)
plt.savefig(RESULTS / "step4_test2_swap_images.png")

# Chart
x = np.arange(5)
plt.figure(figsize=(10, 4.5))
b1 = plt.bar(x - 0.2, on_land, 0.4, label="bird on LAND", color="saddlebrown")
b2 = plt.bar(x + 0.2, on_water, 0.4, label="bird on WATER", color="steelblue")
plt.bar_label(b1, fmt="%.2f")
plt.bar_label(b2, fmt="%.2f")
plt.axhline(0.5, color="black", ls="--", lw=1)
plt.xticks(x, [f"{n}\n({TRUE_CLASS[n]})" for n in names], fontsize=9)
plt.ylabel("P(waterbird)")
plt.ylim(0, 1.15)
plt.legend()
plt.title("Test 2: P(waterbird) for the same bird on land vs. on water")
plt.tight_layout()
plt.savefig(RESULTS / "step4_test2_swap_chart.png")

# ===========================================================================
# Test 3 (H3): is it the colour? Make the grey birds brighter
# ===========================================================================
print("\n=== Test 3: brighter bird vs. water background ===")
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

for ax, name in zip(axes, ["Slaty_Backed_Gull", "Sooty_Albatross"]):
    i = names.index(name)
    values = [ask_model(images[i]),
              ask_model(brighter(images[i], masks[i])),
              ask_model(paste_bird(images[i], masks[i], water))]
    print(f"  {name:20s} original: {values[0]:.2f}   bird 2x brighter: {values[1]:.2f}   on water: {values[2]:.2f}")

    bars = ax.bar(["original", "bird 2x brighter", "bird on water"], values,
                  color=["gray", "gold", "steelblue"])
    ax.bar_label(bars, fmt="%.2f")
    ax.axhline(0.5, color="black", ls="--", lw=1)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("P(waterbird)")
    ax.set_title(name)

plt.suptitle("Test 3: what changes the answer, colour or background?", y=1.03)
plt.tight_layout()
plt.savefig(RESULTS / "step4_test3_colour.png")

# A separate lightness sweep keeps the bird's Lab a/b channels and the background fixed.
print("\n=== Test 3b: controlled bird lightness (Lab L, 0-255) ===")
lightness_targets = [90, 220, 240]
lightness_results = {}
grayscale_results = {}
for i, name in enumerate(names):
    original_l = cv2.cvtColor(images[i], cv2.COLOR_RGB2LAB)[:, :, 0]
    original_mean = float(original_l[masks[i]].mean())
    points = [(original_mean, ask_model(images[i]))]
    grayscale_img = grayscale_bird(images[i], masks[i])
    grayscale_l = cv2.cvtColor(grayscale_img, cv2.COLOR_RGB2LAB)[:, :, 0]
    grayscale_results[name] = (
        float(grayscale_l[masks[i]].mean()),
        ask_model(grayscale_img),
    )
    for target in lightness_targets:
        edited = shift_bird_lightness(images[i], masks[i], target)
        actual_l = cv2.cvtColor(edited, cv2.COLOR_RGB2LAB)[:, :, 0]
        actual_mean = float(actual_l[masks[i]].mean())
        points.append((actual_mean, ask_model(edited)))
    lightness_results[name] = points
    print(
        f"  {name:20s} original L={original_mean:.1f}, P={points[0][1]:.3f}; "
        f"grayscale L={grayscale_results[name][0]:.1f}, "
        f"P={grayscale_results[name][1]:.3f}; "
        + "; ".join(
            f"target {target} -> L={point[0]:.1f}, P={point[1]:.3f}"
            for target, point in zip(lightness_targets, points[1:])
        )
    )

plt.figure(figsize=(9, 5))
for name, points in lightness_results.items():
    points = sorted(points, key=lambda point: point[0])
    actual_l, probabilities = zip(*points)
    line, = plt.plot(actual_l, probabilities, marker="o", label=name)
    gray_l, gray_p = grayscale_results[name]
    plt.scatter([gray_l], [gray_p], marker="x", color=line.get_color(), zorder=3)
plt.axhline(0.5, color="black", ls="--", lw=1)
plt.xlabel("Mean bird lightness (Lab L, 0-255)")
plt.ylabel("P(waterbird)")
plt.ylim(0, 1.05)
plt.title("Test 3b: bird lightness changes with background fixed (x = grayscale)")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(RESULTS / "step4_test3_lightness.png")

# ===========================================================================
# Test 4 (H4): different resize / crop settings
# ===========================================================================
print("\n=== Test 4: different resize / crop settings  (P(waterbird)) ===")
settings = {
    "resize 256 + crop 224 (used so far)": transforms.Compose([transforms.Resize((256, 256)), transforms.CenterCrop(224)]),
    "squash to 224x224": transforms.Resize((224, 224)),
    "keep shape, crop 224": transforms.Compose([transforms.Resize(224), transforms.CenterCrop(224)]),
}

print(f"  {'setting':38s}" + "".join(f"{n[:12]:>14s}" for n in names))
for setting, tf in settings.items():
    values = [ask_model(np.array(tf(Image.open(p).convert("RGB")))) for p in paths]
    print(f"  {setting:38s}" + "".join(f"{v:14.3f}" for v in values))

print(f"\nSaved figures in: {RESULTS}/")
