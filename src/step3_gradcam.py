"""
STEP 3: Where does the model look?  (Grad-CAM)

What:  a heatmap showing which parts of the image the model uses for its
       prediction (red = important, blue = not important).
Why:   tests H1. If the model decides by the background, the red area
       spreads onto the water / land instead of staying on the bird.

Run (from the project folder):  python -m src.step3_gradcam
"""
import matplotlib.pyplot as plt
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from src.common import (RESULTS, TRUE_CLASS, model, to_input, image_paths,
                    short_name, load_image, ask_model, answer)

# Grad-CAM looks at the last convolution block of the network
cam = GradCAM(model=model, target_layers=[model.layer4[-1]])

fig, axes = plt.subplots(2, 5, figsize=(18, 8))

for i, path in enumerate(image_paths()):
    name = short_name(path)
    img = load_image(path)                          # 224x224, what the model sees

    p_water = ask_model(img)
    predicted_class = 1 if p_water > 0.5 else 0     # 0 = landbird, 1 = waterbird
    correct = ("waterbird" if predicted_class == 1 else "landbird") == TRUE_CLASS[name]

    # Heatmap for the predicted class
    x = to_input(Image.fromarray(img)).unsqueeze(0)
    heatmap = cam(input_tensor=x, targets=[ClassifierOutputTarget(predicted_class)])[0]

    # Top row: the image.  Bottom row: the heatmap on top of the image.
    axes[0, i].imshow(img)
    axes[0, i].set_title(f"{name}\ntrue: {TRUE_CLASS[name]}")
    axes[1, i].imshow(show_cam_on_image(img / 255.0, heatmap, use_rgb=True))
    axes[1, i].set_title(f"predicted: {answer(p_water)}", color="green" if correct else "red")

    print(f"{name:20s} true: {TRUE_CLASS[name]:10s} predicted: {answer(p_water)}")

for ax in axes.ravel():
    ax.axis("off")

plt.suptitle("Grad-CAM: where does the model look?  (red = important)", y=1.02)
plt.tight_layout(h_pad=3)
plt.savefig(RESULTS / "step3_gradcam.png")
print(f"\nSaved: {RESULTS / 'step3_gradcam.png'}")
