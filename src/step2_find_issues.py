"""
STEP 2: Find the issues (Task 1: patterns + hypotheses).

Run (from the project folder):  python -m src.step2_find_issues
"""
import matplotlib.pyplot as plt
import pandas as pd

from src.common import (RESULTS, TRUE_CLASS, BACKGROUND, image_paths, short_name,
                    load_image, ask_model)

# ---------------------------------------------------------------------------
# 1. Put everything in one table
# ---------------------------------------------------------------------------
rows = []
for path in image_paths():
    name = short_name(path)
    p_water = ask_model(load_image(path))
    predicted = "waterbird" if p_water > 0.5 else "landbird"
    rows.append({
        "image": name,
        "true": TRUE_CLASS[name],
        "background": BACKGROUND[name],
        "predicted": predicted,
        "confidence": max(p_water, 1 - p_water),
        "correct": predicted == TRUE_CLASS[name],
    })
df = pd.DataFrame(rows)

# Does the background "fit" the class? (waterbird on water, landbird on land)
df["background fits"] = df["true"].str.replace("bird", "") == df["background"]

print("=== All results ===")
print(df.to_string(index=False))

# ---------------------------------------------------------------------------
# Issue 1: errors follow the background
# ---------------------------------------------------------------------------
print("\n=== Issue 1: is it the background? ===")
print(f"  accuracy when background FITS the class:     {df[df['background fits']]['correct'].mean():.0%}")
print(f"  accuracy when background DOES NOT fit:       {df[~df['background fits']]['correct'].mean():.0%}")

# ---------------------------------------------------------------------------
# Issue 2: the model is overconfident
# ---------------------------------------------------------------------------
print("\n=== Issue 2: how sure is the model? ===")
print(f"  accuracy:                     {df['correct'].mean():.0%}")
print(f"  average confidence:           {df['confidence'].mean():.1%}")
print(f"  average confidence if WRONG:  {df[~df['correct']]['confidence'].mean():.1%}")

# ---------------------------------------------------------------------------
# Issue 3: the internal 99% / 98% does not fit
# If the model were 98.5% accurate, how likely are 2+ mistakes in 5 images?
# ---------------------------------------------------------------------------
p = 0.985
chance = 1 - p**5 - 5 * (1 - p) * p**4
print("\n=== Issue 3: does this fit the colleagues' 99% / 98%? ===")
print(f"  chance of 2+ mistakes in 5 images: {chance:.4f}  (about 1 in {1 / chance:.0f})")

# ---------------------------------------------------------------------------
# Issue 4: which direction are the mistakes?
# ---------------------------------------------------------------------------
print("\n=== Issue 4: what kind of mistakes? ===")
print(pd.crosstab(df["true"], df["predicted"], rownames=["true"], colnames=["predicted"]))
print("  -> both mistakes: waterbird predicted as landbird (both photographed on land)")

# ---------------------------------------------------------------------------
# Figure: background fits vs. does not fit
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 5, figsize=(18, 4.5))
for ax, path, (_, r) in zip(axes, image_paths(), df.iterrows()):
    ax.imshow(load_image(path))
    ax.set_title(f"{r['image']}\n{r['true']} on {r['background']}\npredicted: {r['predicted']}",
                 color="green" if r["correct"] else "red")
    ax.axis("off")
plt.suptitle("Step 2: wrong predictions = waterbirds on land", y=1.03)
plt.tight_layout()
plt.savefig(RESULTS / "step2_pattern.png")
print(f"\nSaved: {RESULTS / 'step2_pattern.png'}")

print("""
=== Hypotheses ===
  H1: background cues affect predictions; controlled edits test this in Task 2.
  H2: internal evaluation bias is plausible but cannot be tested without its images,
      labels, and group-level results. The five customer examples do not establish it.
  H3 (alternative): the model learned the bird's COLOUR (white = waterbird, grey = landbird).
      Test bird lightness while holding the background fixed in Task 2.
""")