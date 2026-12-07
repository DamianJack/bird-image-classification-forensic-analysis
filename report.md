# Forensic Analysis of the Waterbird/Landbird Classifier

## Task 1: Initial Inspection and Hypotheses

The model is a ResNet-18 with two classes (0 = landbird, 1 = waterbird). The checkpoint says it was trained with standard ERM on the Waterbirds training split, using ImageNet normalisation. It doesn't give an input size, so we used the usual ResNet-18 setting: resize to 256×256, then centre crop to 224×224. Code: `step1_load_and_predict.py`, `step2_find_issues.py`.

The true class comes from the species (terns, gulls, albatrosses and pelicans are waterbirds, warblers are landbirds). We labelled the background by looking at each photo.

![Predictions](results/step1_predictions.png)

| Image | True class | Background | Prediction |
|---|---|---|---|
| Cape May Warbler | landbird | land (branch) | landbird (100%) ✓ |
| Common Tern | waterbird | water | waterbird (100%) ✓ |
| Slaty-backed Gull | waterbird | land (scrub, sky) | landbird (99.3%) ✗ |
| Sooty Albatross | waterbird | land (nest) | landbird (99.7%) ✗ |
| White Pelican | waterbird | water | waterbird (100%) ✓ |

### What stands out

In these five examples, all three birds on their typical class-associated backgrounds are classified correctly, while both waterbirds photographed on land are wrong.

![Pattern](results/step2_pattern.png)

Both mistakes go the same way, waterbird to landbird. We have no landbird on water, so we can't say whether the opposite error happens too.

The model is also confidently wrong. Average confidence is 99.8% while accuracy is 60%, and the two errors come with 99.3% and 99.7%. The gull and albatross are large, sharp, typical seabirds, so a hard image doesn't explain it either.

The internal numbers don't fit at first glance. If five independent images came from the same population as a model with 98.5% accuracy, two or more errors would have probability

$$1 - 0.985^5 - 5 \cdot 0.015 \cdot 0.985^4 \approx 0.002 \quad (\text{about 1 in 458}),$$

but these five customer examples are not a random sample from the colleagues' test set. This calculation is only a conditional comparison; it does not prove that the internal and customer image distributions differ.

One more thing: the two wrong birds are grey and the correct waterbirds are white. With five images, colour fits the errors as well as the background does.

### Hypotheses

- **H1 (main), background shortcut.** The model has learned to recognise water vs. land, alongside or instead of the bird. That explains why it's right when the background fits, wrong when it doesn't, and very sure either way.
- **H2, potentially biased internal evaluation.** If the colleagues' test set mostly showed birds on their typical backgrounds, that correlation could have been rewarded and produced high aggregate accuracy. This needs the test-set background/class breakdown to verify; real photos can show waterbirds on land (nests, cliffs, or coasts).
- **H3 (alternative), colour shortcut.** White bird means waterbird, dark bird means landbird.
- **H4 (alternative), preprocessing mismatch.** The customer images are resized or cropped differently than in training.

H1 is the main explanation to test. H2 could explain the gap between aggregate internal accuracy and customer failures, but cannot be verified without the colleagues' evaluation data. H3 and H4 are alternatives to test rather than assume away.

## Task 2: Forensic Analysis

### Plan

| Hypothesis | If true we expect | Test |
|---|---|---|
| H1 | attention spreads onto the background; removing the bird keeps the answer; the same bird on water flips to waterbird | Grad-CAM, remove the bird, swap the background |
| H2 | internal accuracy is lower on atypical bird/background combinations than on typical combinations | compare accuracy by bird class and background in the colleagues' test set; unavailable here |
| H3 | brightening the grey birds flips them to waterbird | change only the bird's brightness |
| H4 | other resize/crop settings change the predictions | predict with three settings |

Grad-CAM shows where the model looks but not what causes the decision, so the controlled experiments carry the main evidence. Each changes one thing and compares P(waterbird) before and after. We dropped occlusion sensitivity: small patches can't hide a background that fills most of the image, while the experiments can replace all of it. We don't have the colleagues' test data, so H2 can only be argued.

Code: `step3_gradcam.py`, `step4_experiments.py`. Figures are in `results/`.

### Method 1: Grad-CAM

Grad-CAM builds a heatmap of the regions that support the predicted class, from the last convolutional block (`layer4`, a 7×7 grid upsampled to the image). If the model decides by the bird, the heat should sit on the bird. Under H1 it should spread onto water or land.

![Grad-CAM](results/step3_gradcam.png)

The strongest heat is on or near the bird in all five images. Some lower-intensity activation extends into nearby scene regions, such as branches around the warbler and water around the tern and pelican. For the gull, the strongest area is around the lower body and adjacent scrub; for the albatross, most activation is on the head and body, with some spread into nearby nest/rock. These overlays do not show clean separation between bird and background.

This is consistent with the model using bird and scene information, but does not prove which pixels cause a prediction. At 7×7, bird edges and nearby background are blurred together. The controlled interventions below provide the stronger evidence for H1.

### Method 2: Controlled experiments

We separated each bird from its background with a mask from a pre-trained Mask R-CNN (COCO class "bird"), checked by eye in `results/masks_check.png`.

**Test 1, remove the bird (H1).** We erased the bird and filled the gap with OpenCV inpainting. If the model needs the bird, the answer should change.

| Image | Original | Bird removed/inpainted |
|---|---|---|
| Warbler | landbird 100% | landbird 97% |
| Tern | waterbird 100% | waterbird 98% |
| Gull | landbird 99% | landbird 100% |
| Albatross | landbird 100% | landbird 100% |
| Pelican | waterbird 100% | waterbird 99% |

All five retain the same class after the masked bird region is inpainted, with high softmax confidence. The inpainted pelican image is still classified as waterbird and the inpainted albatross image as landbird. This supports the claim that these edited scenes can sustain the original decisions, but segmentation and inpainting artifacts mean this is not a clean test of an untouched background alone.

**Test 2, same bird on a different background (H1).** We pasted each bird's masked pixels onto inpainted land (the albatross scene) and water (the pelican scene) backgrounds. Within each pair, the bird pixels are unchanged and the non-bird scene pixels are replaced; the composites also introduce mask-edge and inpainting artifacts.

| Bird | On land | On water |
|---|---|---|
| Warbler (landbird) | landbird 100% | landbird 100% |
| Tern (waterbird) | waterbird 100% | waterbird 100% |
| Gull (waterbird) | landbird 98% | waterbird 99% |
| Albatross (waterbird) | landbird 99% | waterbird 97% |
| Pelican (waterbird) | waterbird 100% | waterbird 100% |

![Background swap](results/step4_test2_swap_chart.png)

The gull changes from about 98% landbird on land to 99% waterbird on water; the albatross changes from about 99% landbird to 97% waterbird, with the same bird pixels in each pair. The warbler, tern, and pelican keep their labels on both backgrounds. This is the strongest evidence for H1 on the two customer failures: the background intervention can reverse their outputs, while the other examples show the model is not simply applying a universal water-versus-land rule. The experiment cannot identify the exact visual cue within the replacement background, and the composite artifacts remain a limitation.

**Test 3, brighter bird (H3).** We doubled the brightness of only the bird pixels. P(waterbird):

| Bird | Original | 2× brighter | On water |
|---|---|---|---|
| Gull | 0.01 | 0.06 | 0.99 |
| Albatross | 0.00 | 0.05 | 0.97 |

Brightening raises P(waterbird) slightly but leaves both predictions below 0.5, while changing the background flips them. This argues against a simple brightness-only explanation for these two errors; it does not rule out every possible colour cue.

**Test 4, resize and crop (H4).** P(waterbird) under three settings:

| Setting | Warbler | Tern | Gull | Albatross | Pelican |
|---|---|---|---|---|---|
| Resize to 256×256, centre crop 224×224 (default) | 0.000 | 1.000 | 0.007 | 0.003 | 1.000 |
| Squash to 224×224 | 0.000 | 1.000 | 0.001 | 0.001 | 1.000 |
| Keep aspect ratio, resize short side to 224, centre crop 224×224 | 0.000 | 1.000 | 0.008 | 0.091 | 1.000 |

No class changes across these settings, although confidence does change: for example, the albatross reaches P(waterbird) = 0.091 with aspect-preserving resize but remains below the 0.5 decision threshold. This does not support preprocessing as the cause of the two wrong labels under the tested settings. The checkpoint does not document the training-time resize/crop transform, so these checks cannot establish whether the tested settings match the original training or deployment pipeline.

## Task 3: Diagnosis and Verification

### 3.1 Final diagnosis

**The model is sensitive to background changes in the controlled examples.** When the gull and albatross are placed on a water background instead of a land background, their predicted classes flip from landbird to waterbird. This supports a learned background shortcut (land → landbird, water → waterbird) in these examples, but does not establish that background alone caused the original errors.

The diagnosis has limits. The other three birds keep their class on either background in the edited composites, so the model does not rely on scenery alone in these tests. Five images also cannot tell us how often this failure occurs in real use.

### 3.2 Summary of evidence

The experiments were rerun from the repository scripts.

#### Quantitative analysis

| Customer examples | Correct |
|---|---|
| Typical bird/background combination | 3/3 |
| Atypical combination (waterbird on land) | 0/2 |
| Total | 3/5 |

Both errors have about 99% softmax confidence, making them high-confidence errors rather than predictions near the 0.5 decision threshold. ([Original predictions](results/step1_predictions.png))

#### Visualization

Grad-CAM heat is strongest on or near the bird, with some heat on nearby scene areas ([maps](results/step3_gradcam.png)). On its own, this does **not** establish a background shortcut. The final feature map is only 7×7, and a heat map shows where the model responds, not what would change its answer. We therefore tested the cause with interventions.

#### Controlled experiments

| Experiment | What changed | Result | Conclusion |
|---|---|---|---|
| Bird removal ([images](results/step4_test1_remove_bird.png), [masks](results/masks_check.png)) | Bird masked and inpainted | All 5 edited images keep their original class, with 97–100% confidence | Consistent with scene context influencing predictions; masks and inpainting mean this does not prove that the scene alone is sufficient |
| Background swap ([composites](results/step4_test2_swap_images.png), [chart](results/step4_test2_swap_chart.png)) | Bird pixels held fixed while the surrounding background is replaced | Gull and albatross flip; the other 3 do not | Supports background influence in the edited examples; compositing artefacts limit stronger causal claims |
| Brightness ([images](results/step4_test3_colour.png)) | Brightness doubled | Gull and albatross stay landbird | Brightness doubling alone does not explain the errors under this test |
| Resize/crop | Three preprocessing settings | All 5 keep their class | The errors persist across the tested settings |

P(waterbird) for the two misclassified birds (decision threshold 0.5):

| Intervention | Gull | Albatross |
|---|---|---|
| Swap: land background | about 0.02 | about 0.01 |
| Swap: water background | **about 0.99** | **about 0.97** |
| Brightness: before → after | 0.01 → 0.06 | 0.00 → 0.05 |

Across the three resize/crop settings, albatross P(waterbird) ranges from 0.001 to 0.091, still far below 0.5.

### 3.3 Why the evidence supports this diagnosis

1. **The failure pattern raises the hypothesis.** Both errors are atypical combinations and all three typical examples are correct. This is only a correlation in five images.
2. **Bird removal is consistent with scene context influencing the output.** The inpainted land scenes still give "landbird" for the gull and albatross images, but mask and inpainting artefacts mean this does not show that the bird is unnecessary in an unedited image.
3. **The background swap shows that changing the background can change the output.** The bird pixels are held fixed while the surrounding pixels are replaced, and both predictions move from confidently wrong to confidently correct. This is our strongest evidence, although compositing artefacts remain a limitation.
4. **The tested alternatives do not reproduce this effect.** Doubling brightness raises P(waterbird) by only about 0.05, and no resize/crop setting changes a class. The background swap changes it by roughly 0.96 or more.

Bird removal and background swap both involve image editing, which leaves artefacts. They point in the same direction, but they do not identify which background detail (water, texture, colour or horizon) the model uses.

### 3.4 Verdicts on the initial hypotheses

| Hypothesis | Verdict | Evidence |
|---|---|---|
| H1: background shortcut | **Supported** for these edited examples as background *sensitivity*, not exclusive reliance | Bird removal retains the original classes; background swaps flip both errors but not the other three. Editing artefacts limit the causal claim |
| H2: biased internal evaluation | **Not verified** (plausible) | No internal test set, evaluation script or metric counts are available |
| H3: colour shortcut | **Brightness explanation rejected**; broader colour hypothesis **unresolved** | Doubling brightness flips neither error; hue and saturation were not tested |
| H4: preprocessing mismatch | **Not supported** by the tested variants; actual mismatch **unverified** | Three resize/crop settings keep all classes; the training transform is undocumented |

### 3.5 Why the internal accuracy could be so high

Overall accuracy is an average weighted by how often each kind of image appears:

`overall = (1 − p) × accuracy on typical images + p × accuracy on atypical images`

Here `p` is the share of atypical images in the test set. A rare group therefore has little influence on the total. The table below is an **illustration, not a measurement**. It assumes perfect accuracy on typical images and shows the largest `p` that still gives 98.5% overall.

| Assumed accuracy on atypical images | Largest possible share of atypical images |
|---|---|
| 0% | 1.5% |
| 50% | 3% |
| 80% | 7.5% |
| 90% | 15% |

So a model can report about 98.5% while performing badly on atypical images, provided these are rare in the test set. If training and test data share the same bird/background correlation, the shortcut is rewarded in both.

**What our evidence shows and does not show:** our experiments show that the background can change the model's answers, and a test made up mostly of typical photos could easily miss this. They do not show that the internal test set was imbalanced, because we do not have it. The "1 in 458" estimate is the chance of at least two errors in five photos, assuming each photo was independently sampled from the same population as the reported 98.5%-accurate evaluation (a 1.5% error chance per photo). The customer examples are not known to be a random sample, so this estimate does not prove that the internal and customer image distributions differ.

**How to verify H2:** obtain the internal test set, label each image by bird type and background, and report the image count and accuracy for all four groups, plus the worst-group accuracy. H2 would be supported if atypical groups are rare and clearly less accurate. It would be weakened if the groups are balanced and accuracy is high in all of them.

### 3.6 Limitations and reproducibility

- There are only five customer images, so no failure rate can be estimated.
- The masks are automatic, and inpainting and pasting create artefacts that may affect the results.
- Confidence values are softmax scores; five images are too few to judge calibration.
- `src/common.py` reads the supplied photos from `images/`.
- Before the controlled tests, run `python -m src.make_masks`. It writes masks to `data/masks/` (ignored by version control) and downloads pretrained segmentation weights on first use.
- The checkpoint does not identify the training-time resize/crop transform, so the resize experiment only tests sensitivity to plausible transforms.
