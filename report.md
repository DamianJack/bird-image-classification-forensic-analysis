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

The errors follow the background. Every bird on its typical background is classified correctly (3/3), and both waterbirds photographed on land are wrong (0/2).

![Pattern](results/step2_pattern.png)

Both mistakes go the same way, waterbird to landbird. We have no landbird on water, so we can't say whether the opposite error happens too.

The model is also confidently wrong. Average confidence is 99.8% while accuracy is 60%, and the two errors come with 99.3% and 99.7%. The gull and albatross are large, sharp, typical seabirds, so a hard image doesn't explain it either.

The internal numbers don't fit. At the reported ~98.5% accuracy, two or more errors in five images has a probability of

$$1 - 0.985^5 - 5 \cdot 0.015 \cdot 0.985^4 \approx 0.002 \quad (\text{about 1 in 458}),$$

so the customer's images must differ from the ones used internally.

One more thing: the two wrong birds are grey and the correct waterbirds are white. With five images, colour fits the errors as well as the background does.

### Hypotheses

- **H1 (main), background shortcut.** The model has learned to recognise water vs. land, alongside or instead of the bird. That explains why it's right when the background fits, wrong when it doesn't, and very sure either way.
- **H2, biased internal evaluation.** The colleagues' test images mostly showed birds on their typical background, so the shortcut was rewarded and gave 99%/98%. Real photos often show waterbirds on land (nests, cliffs, flying over coasts), where it fails.
- **H3 (alternative), colour shortcut.** White bird means waterbird, dark bird means landbird.
- **H4 (alternative), preprocessing mismatch.** The customer images are resized or cropped differently than in training.

H1 and H2 together explain both the good internal results and the customer's experience. H3 and H4 have to be ruled out.

## Task 2: Forensic Analysis

### Plan

| Hypothesis | If true we expect | Test |
|---|---|---|
| H1 | attention spreads onto the background; removing the bird keeps the answer; the same bird on water flips to waterbird | Grad-CAM, remove the bird, swap the background |
| H2 | correct when the background fits, wrong when it doesn't | argued from H1 and the probability above |
| H3 | brightening the grey birds flips them to waterbird | change only the bird's brightness |
| H4 | other resize/crop settings change the predictions | predict with three settings |

Grad-CAM shows where the model looks but not what causes the decision, so the controlled experiments carry the main evidence. Each changes one thing and compares P(waterbird) before and after. We dropped occlusion sensitivity: small patches can't hide a background that fills most of the image, while the experiments can replace all of it. We don't have the colleagues' test data, so H2 can only be argued.

Code: `step3_gradcam.py`, `step4_experiments.py`. Figures are in `results/`.

### Method 1: Grad-CAM

Grad-CAM builds a heatmap of the regions that support the predicted class, from the last convolutional block (`layer4`, a 7×7 grid upsampled to the image). If the model decides by the bird, the heat should sit on the bird. Under H1 it should spread onto water or land.

![Grad-CAM](results/step3_gradcam.png)

The heat is centred on or around the bird in all five images, so the bird isn't ignored. But it spreads well past the outline, onto the water around the tern and pelican and the branches around the warbler. For the gull, the "landbird" evidence sits on the lower half of the bird, the part in front of the brown scrub; the head and wings against the grey sky get almost nothing. For the albatross it spreads onto the nest and rock.

So the model uses the bird together with its surroundings, and in both failures the landbird evidence is where land is visible. That fits H1 but is weak on its own. At 7×7 the bird's edge and the background next to it blur together, and Grad-CAM only shows correlation.

### Method 2: Controlled experiments

We separated each bird from its background with a mask from a pre-trained Mask R-CNN (COCO class "bird"), checked by eye in `results/masks_check.png`.

**Test 1, remove the bird (H1).** We erased the bird and filled the gap with OpenCV inpainting. If the model needs the bird, the answer should change.

| Image | With bird | Bird removed |
|---|---|---|
| Warbler | landbird 100% | landbird 97% |
| Tern | waterbird 100% | waterbird 98% |
| Gull | landbird 99% | landbird 100% |
| Albatross | landbird 100% | landbird 100% |
| Pelican | waterbird 100% | waterbird 99% |

All five keep their answer with almost the same confidence, with no bird in the picture. An empty lake is a "waterbird", an empty nest a "landbird". The background alone is enough, which supports H1.

**Test 2, same bird on a different background (H1).** We pasted each bird onto an empty land background (the albatross's nest) and an empty water background (the pelican's lake). The bird pixels are identical; only the background changes.

| Bird | On land | On water |
|---|---|---|
| Warbler (landbird) | landbird 100% | landbird 100% |
| Tern (waterbird) | waterbird 100% | waterbird 100% |
| Gull (waterbird) | landbird 98% | waterbird 99% |
| Albatross (waterbird) | landbird 99% | waterbird 97% |
| Pelican (waterbird) | waterbird 100% | waterbird 100% |

![Background swap](results/step4_test2_swap_chart.png)

The gull and albatross flip completely, from about 99% landbird to 97–99% waterbird, with the same bird pixels. The tern, pelican and warbler keep their label on both backgrounds, so the model has learned something about those distinctive birds. This supports a refined H1: the model combines bird and background, and the background decides when the bird isn't clearly recognised. That's what happened to the customer's gull and albatross.

**Test 3, brighter bird (H3).** We doubled the brightness of only the bird pixels. P(waterbird):

| Bird | Original | 2× brighter | On water |
|---|---|---|---|
| Gull | 0.01 | 0.06 | 0.99 |
| Albatross | 0.00 | 0.05 | 0.97 |

Brightening barely moves the prediction, while changing the background flips it. H3 is rejected.

**Test 4, resize and crop (H4).** P(waterbird) under three settings:

| Setting | Warbler | Tern | Gull | Albatross | Pelican |
|---|---|---|---|---|---|
| Resize 256, crop 224 (default) | 0.000 | 1.000 | 0.007 | 0.003 | 1.000 |
| Squash to 224×224 | 0.000 | 1.000 | 0.001 | 0.001 | 1.000 |
| Keep aspect ratio, crop 224 | 0.000 | 1.000 | 0.008 | 0.091 | 1.000 |

Nothing changes, and the gull and albatross stay confidently wrong. H4 is rejected.

## Conclusion

| Hypothesis | Evidence | Verdict |
|---|---|---|
| H1 background shortcut | Grad-CAM spreads onto the background; the background alone reproduces 5/5 predictions; the gull and albatross flip when only the background changes | supported |
| H2 biased evaluation | errors only when the background doesn't fit; 2 errors in 5 is about 1 in 458 at the reported accuracy | consistent, but not proven |
| H3 colour | brightening the birds changes nothing | rejected |
| H4 preprocessing | three settings give the same predictions | rejected |

The model has learned a shortcut: water in the picture means waterbird, land means landbird. It does use the bird and recognises distinctive species like the tern, pelican and warbler on any background. For birds it doesn't recognise clearly, the background decides. If the internal test images mostly showed birds on their usual background, the shortcut is almost always right, which explains 99%/98%. The customer photographs waterbirds on land, a gull over scrubland and an albatross on its nest, and there the shortcut is wrong with more than 99% confidence.

### Limitations

- We looked at five images. They show the shortcut exists and causes these errors, not how often it happens in the customer's data.
- Erasing and pasting birds leaves blurred patches and sharp edges. The effects are large and consistent, so the artefacts alone are unlikely to explain them.
- Grad-CAM is coarse (7×7) and only correlational. The causal evidence comes from the experiments.
- The masks come from an automatic segmentation model and are approximate.
- H2 can't be confirmed without the colleagues' test data.
