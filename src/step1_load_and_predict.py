"""
STEP 1: Load the images and the model, then predict.

Run (from the project folder):  python -m src.step1_load_and_predict
"""
import matplotlib.pyplot as plt
import torch

from src.common import (RESULTS, TRUE_CLASS, image_paths, short_name, load_image,
                    ask_model, answer)

# ---------------------------------------------------------------------------
# 1. What is inside the model file?
# ---------------------------------------------------------------------------
checkpoint = torch.load("waterbirds_erm_resnet18_biased.pt", map_location="cpu", weights_only=False)

print("=== Model file ===")
for key, value in checkpoint.items():
    if key != "state_dict":
        print(f"  {key}: {value}")
print(f"  last layer: {tuple(checkpoint['state_dict']['fc.weight'].shape)}  -> 512 features to 2 classes")

# ---------------------------------------------------------------------------
# 2. Predict every image
# ---------------------------------------------------------------------------
print("\n=== Predictions ===")
fig, axes = plt.subplots(1, 5, figsize=(18, 4.5))

for ax, path in zip(axes, image_paths()):
    name = short_name(path)
    img = load_image(path)
    p_water = ask_model(img)
    predicted = "waterbird" if p_water > 0.5 else "landbird"
    correct = predicted == TRUE_CLASS[name]

    print(f"  {name:20s} true: {TRUE_CLASS[name]:10s} predicted: {answer(p_water):17s} "
          f"{'CORRECT' if correct else 'WRONG'}")

    ax.imshow(img)
    ax.set_title(f"{name}\ntrue: {TRUE_CLASS[name]}\npredicted: {answer(p_water)}",
                 color="green" if correct else "red")
    ax.axis("off")

plt.suptitle("Step 1: model predictions (green = correct, red = wrong)", y=1.03)
plt.tight_layout()
plt.savefig(RESULTS / "step1_predictions.png")
print(f"\nSaved: {RESULTS / 'step1_predictions.png'}")
