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
| H2 | internal accuracy is lower on atypical bird/background combinations than on typical combinations | compare group counts and accuracy in the colleagues' test set; it is not included in this repository |
| H3 | changing bird lightness or colour changes predictions in the expected direction | alter only masked bird pixels while keeping the background fixed |
| H4 | other resize/crop settings change the predictions | predict with three settings |

Grad-CAM shows where the model looks but not what causes the decision, so the controlled experiments carry the main evidence. Each changes one thing and compares P(waterbird) before and after. We dropped occlusion sensitivity: small patches can't hide a background that fills most of the image, while the experiments can replace all of it. The repository has the five customer photos and their masks, but no colleagues' test images, labels, or group-level evaluation results. H2 therefore cannot be tested from the available files.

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

**Test 3, brighter bird (H3).** We doubled the RGB values of only the bird pixels, clipping values at 255. P(waterbird):

| Bird | Original | 2× brighter | On water |
|---|---|---|---|
| Gull | 0.01 | 0.06 | 0.99 |
| Albatross | 0.00 | 0.05 | 0.97 |

This modest brightness edit raises both scores but does not flip either class. To separate bird lightness from hue and saturation, we ran another controlled test.

**Test 3b, bird colour and brightness (H3).** We kept each background unchanged. First, we turned only the masked bird pixels grayscale while keeping their brightness about the same. Then we made only those bird pixels darker or brighter while trying to preserve their colours. The brightness scale runs from 0 (black) to 255 (white); clipping means the edited pixels may not reach the target exactly. The chart shows P(waterbird), with x markers for the grayscale versions.

![Bird brightness experiment](results/step4_test3_lightness.png)

| Image | Original | Grayscale (brightness kept) | Darker (target 90) | Brighter (target 220) | Very bright (target 240) |
|---|---:|---:|---:|---:|---:|
| Warbler | 0.000 | 0.000 | 0.000 | 0.005 | 0.016 |
| Tern | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Gull | 0.007 | 0.012 | 0.008 | 0.375 | **0.735** |
| Albatross | 0.003 | 0.044 | 0.010 | 0.012 | 0.025 |
| Pelican | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

Only the strongly brightened gull crosses the 0.5 decision threshold: the average brightness of pixels marked as the gull reaches about 224, and P(waterbird) rises from 0.007 to 0.735. The albatross pixels reach about 230 after the same edit, but the model still predicts landbird (P = 0.025). The tern and pelican remain waterbirds even after their bird pixels are darkened to an average near 90. Grayscale conversion raises P(waterbird) from 0.003 to 0.044 for the albatross and from 0.007 to 0.012 for the gull, but flips neither class. These results show that colour and brightness can affect scores, and that extreme brightening can change the gull's class; they do not support a simple colour rule that explains both customer errors. The synthetic edits may also look unlike natural birds.

**Test 4, resize and crop (H4).** P(waterbird) under three settings:

| Setting | Warbler | Tern | Gull | Albatross | Pelican |
|---|---|---|---|---|---|
| Resize to 256×256, centre crop 224×224 (default) | 0.000 | 1.000 | 0.007 | 0.003 | 1.000 |
| Squash to 224×224 | 0.000 | 1.000 | 0.001 | 0.001 | 1.000 |
| Keep aspect ratio, resize short side to 224, centre crop 224×224 | 0.000 | 1.000 | 0.008 | 0.091 | 1.000 |

No class changes across these settings, although confidence does change: for example, the albatross reaches P(waterbird) = 0.091 with aspect-preserving resize but remains below the 0.5 decision threshold. This does not support preprocessing as the cause of the two wrong labels under the tested settings. The checkpoint does not document the training-time resize/crop transform, so these checks cannot establish whether the tested settings match the original training or deployment pipeline.

## Task 3: Diagnosis and Verification

### 3.1 Final diagnosis

The strongest evidence is that the model is sensitive to background changes. Keeping the bird pixels fixed and replacing land with water flips both misclassified waterbirds from landbird to waterbird. This supports a background shortcut in these edited examples, but does not prove that the background alone caused the original mistakes.

The colour tests add a smaller, more specific finding: making the gull extremely bright also changes its class, while the albatross remains wrong. So brightness may contribute to the gull error, but it does not explain both errors. The five customer photos are too few to estimate how often these failures occur in normal use.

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
| Bird colour/brightness ([brightness](results/step4_test3_colour.png), [colour controls](results/step4_test3_lightness.png)) | Bird pixels brightened, turned grayscale, or darkened/lightened; background fixed | Strong brightening flips the gull only; albatross stays landbird and darkened tern/pelican stay waterbird | Brightness affects the gull prediction, but does not explain both errors |
| Resize/crop | Three preprocessing settings | All 5 keep their class | The errors persist across the tested settings |

P(waterbird) for the two misclassified birds (decision threshold 0.5):

| Intervention | Gull | Albatross |
|---|---|---|
| Swap: land background | about 0.02 | about 0.01 |
| Swap: water background | **about 0.99** | **about 0.97** |
| Brightness: before → after | 0.01 → 0.06 | 0.00 → 0.05 |

Across the three resize/crop settings, albatross P(waterbird) ranges from 0.001 to 0.091, still far below 0.5.

### 3.3 Why the evidence supports this diagnosis

1. **The original pattern suggests a background problem.** Both errors are waterbirds photographed on land; the other three examples have their usual bird/background pairing. Five photos show a pattern, not how common it is.
2. **The background swap is the clearest intervention.** With the bird pixels held fixed, the gull and albatross change from landbird on land to waterbird on water. The other three labels stay the same. The image composites may introduce artefacts, so this is evidence of sensitivity, not proof about every natural image.
3. **Bird removal is supporting, but weaker, evidence.** All five inpainted images keep their original class. Masks and inpainting change the image, so this does not prove that a natural background alone is sufficient.
4. **The colour results are mixed.** Doubling brightness raises both error scores only slightly. More extreme brightening changes the gull from P(waterbird) = 0.007 to 0.735, but the albatross only reaches 0.025. Darkening the tern and pelican does not change their waterbird labels. This points to brightness affecting the gull, not to one colour rule explaining both errors.
5. **The tested resize/crop changes do not flip any labels.** Confidence moves, but all five classes stay the same. Since the training transform is not documented, this cannot rule out every possible preprocessing mismatch.

Bird removal and background swap both involve image editing, which leaves artefacts. They point in the same direction, but they do not identify which background detail (water, texture, colour or horizon) the model uses.

### 3.4 Verdicts on the initial hypotheses

| Hypothesis | Verdict | Evidence |
|---|---|---|
| H1: background shortcut | **Supported:** the model is sensitive to the background but does not rely on it alone | All five predictions stayed the same after the bird was removed. Swapping the background flipped both wrong predictions, but not the other three. Image-editing artefacts may have influenced these results. |
| H2: biased internal evaluation | **Cannot be verified** | The dataset has only the five customer photos and their masks. It has no internal test images, labels or results per bird/background group. |
| H3: colour shortcut | **Partly supported for the gull only:** it does not explain both errors | Extreme lightening flipped the gull, but not the albatross. The darkened tern and pelican were still classified as waterbirds. Converting to grayscale changed no predictions. |
| H4: preprocessing mismatch | **Not indicated, but not ruled out** | All five predictions stayed the same across three resize/crop settings, although confidence changed. The training preprocessing is undocumented, so we do not know whether any setting matches it. |

### 3.5 Why the internal accuracy could be so high

Overall accuracy is an average weighted by how often each kind of image appears:

`overall = (1 − p) × accuracy on typical images + p × accuracy on atypical images`

Here, typical images are landbirds on land and waterbirds on water; atypical images have the opposite pairings. `p` is the share of atypical images in the test set. A rare group therefore has little influence on the total. The table below is an **illustration, not a measurement**. It assumes perfect accuracy on typical images and shows the largest `p` that still gives 98.5% overall.

| Assumed accuracy on atypical images | Largest possible share of atypical images |
|---|---|
| 0% | 1.5% |
| 50% | 3% |
| 80% | 7.5% |
| 90% | 15% |

So a model can report about 98.5% while performing badly on atypical images, provided these are rare in the test set. If training and test data share the same bird/background correlation, the shortcut is rewarded in both.

**What our evidence shows and does not show:** the experiments show that changing the background can change the model's answers, and the lightness edit can change the gull's answer. They do not show that the internal test set was imbalanced, because we do not have it. The "1 in 458" estimate is the chance of at least two errors in five photos only if each photo were an independent random sample from the same population as a model with 98.5% accuracy. These customer photos are not known to be such a sample, so that calculation does not prove that the internal and customer image distributions differ.

**How to verify H2:** obtain the internal test set, label each image by bird type and background, and report the image count and accuracy for all four groups, plus the worst-group accuracy. H2 would be supported if atypical groups are rare and clearly less accurate. It would be weakened if the groups are balanced and accuracy is high in all of them.

### 3.6 Limitations and reproducibility

- There are only five customer images, so no failure rate can be estimated.
- The masks are automatic, and inpainting, pasting, and synthetic colour/lightness edits can create artefacts or unnatural images.
- Confidence values are softmax scores; five images are too few to judge calibration.
- `src/common.py` reads the supplied photos from `data/images/`.
- Before the controlled tests, run `python -m src.make_masks`. It writes masks to `data/masks/` (ignored by version control) and downloads pretrained segmentation weights on first use.
- The checkpoint does not identify the training-time resize/crop transform, so the resize experiment only tests sensitivity to plausible transforms.
