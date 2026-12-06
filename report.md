# Forensic Analysis of the Waterbird/Landbird Classifier

## Task 1: Initial Inspection and Hypothesis Formation

### Setup

The provided model is a ResNet-18 with two output classes (0 = landbird, 1 = waterbird). According to the checkpoint metadata it was trained with standard training (ERM) on the "Waterbirds training split", using ImageNet normalisation. The checkpoint does not state the input size, so we use the common setting for ResNet-18: resize to 256×256 and centre crop to 224×224. The scripts are `step1_load_and_predict.py` and `step2_find_issues.py`.

### The customer images and the model's predictions

The true class follows from the species: terns, gulls, albatrosses and pelicans are waterbirds, warblers are landbirds. The background was labelled by looking at each photo.

![Predictions](results/step1_predictions.png)

| Image | True class | Background | Scene | Prediction | Correct |
|---|---|---|---|---|---|
| Cape May Warbler | landbird | land | perched on a lichen-covered branch | landbird (100%) | ✓ |
| Common Tern | waterbird | water | on a post above open water | waterbird (100%) | ✓ |
| Slaty-backed Gull | waterbird | land | flying, grey sky above brown scrub | **landbird (99.3%)** | ✗ |
| Sooty Albatross | waterbird | land | sitting on its nest (soil, grass, rock) | **landbird (99.7%)** | ✗ |
| White Pelican | waterbird | water | swimming on a lake | waterbird (100%) | ✓ |

### Patterns in the model's behaviour

**1. The errors follow the background.** All three correct predictions show a bird on its typical background (landbird on land, waterbirds on water). Both errors are waterbirds photographed on land. Grouping the images by whether the background fits the class gives a perfect split:

| | Images | Correct |
|---|---|---|
| Background fits the class | warbler, tern, pelican | 3 / 3 (100%) |
| Background does not fit the class | gull, albatross | 0 / 2 (0%) |

![Pattern](results/step2_pattern.png)

**2. Only one kind of error.** Both mistakes go in the same direction: waterbird predicted as landbird. None of the images shows a landbird on water, so we cannot tell from these images whether the opposite error also occurs.

**3. The model is confidently wrong.** The average confidence is 99.8% while the accuracy is 60%. Even the two wrong predictions are made with 99.3% and 99.7% confidence. The confidence gives no warning that something is wrong, which suggests the model relies on a cue that it considers very reliable.

**4. The misclassified birds are not difficult cases.** The gull and albatross are large, sharp and typical seabirds. A small, blurred or hidden bird therefore does not explain the errors.

**5. The internal results do not fit the customer images.** If the model really had the reported accuracy (99% / 98%, on average about 98.5%), the probability of two or more mistakes in five images would be

$$P(\geq 2 \text{ errors}) = 1 - 0.985^5 - 5 \cdot 0.015 \cdot 0.985^4 \approx 0.002 \quad (\text{about 1 in 458}).$$

The customer images must therefore differ systematically from the images used in the internal evaluation.

**6. A second visible difference: colour.** The misclassified birds are grey, while the correctly classified waterbirds are white. With only five images, colour explains the errors just as well as the background, so it must be treated as a competing explanation.

### Hypotheses

From these patterns we formulate the following hypotheses about what the model has learned and why the internal evaluation did not reveal the problem:

- **H1 (main): background shortcut.** The model has learned to recognise the background (water vs. land) rather than, or in addition to, the bird. It predicts "waterbird" when it sees water and "landbird" when it sees land. This explains patterns 1–3: the model is right when the background fits, wrong when it does not, and very confident because the background is an easy and usually reliable cue.
- **H2: biased internal evaluation.** The colleagues' test images mostly showed birds on their typical background, so the shortcut gave the right answer and produced the high accuracy. Real-world customer photos often show waterbirds on land (nests, cliffs, flying over coasts), where the shortcut fails. This explains pattern 5.
- **H3 (alternative): colour shortcut.** The model learned "white bird → waterbird, dark bird → landbird" (pattern 6).
- **H4 (alternative): preprocessing mismatch.** The customer images are resized or cropped differently than during training, so the model receives unfamiliar inputs.

H1 and H2 together would explain both the excellent internal results and the customer's experience. H3 and H4 are competing explanations that must be ruled out. The hypotheses are tested in Task 2.

## Task 2: Forensic Analysis

### Test plan

Each hypothesis states what we expect to observe if it is true and what would contradict it. The tests are defined before running them, so every experiment can provide evidence either for or against the hypothesis.

| | Hypothesis | Expected if true | Expected if false | Test |
|---|---|---|---|---|
| **H1** (main) | **Background shortcut:** the model decides mainly by the background (water → waterbird, land → landbird) rather than by the bird itself. | The model's attention lies largely on the background. Removing the bird does not change the prediction. Placing the same bird on water flips the prediction to waterbird. | Attention lies on the bird. Removing the bird changes the prediction. Changing only the background has no effect. | Grad-CAM, removing the bird, swapping the background |
| **H2** | **Biased internal evaluation:** the colleagues' test images mostly showed birds on their typical background, so the shortcut was rewarded and produced the reported 99% / 98% accuracy. | The model is correct when the background fits the class and fails when it does not. | The model also fails on images with typical backgrounds. | Argued from the H1 results and the probability calculation |
| **H3** (alternative) | **Colour shortcut:** the model learned "white bird → waterbird, dark bird → landbird". | Making the grey gull and albatross brighter flips their prediction to waterbird. | Brightening the bird has little or no effect. | Changing only the brightness of the bird |
| **H4** (alternative) | **Preprocessing mismatch:** the customer images are resized or cropped differently than during training, so the model receives unfamiliar inputs. | Different resize/crop settings change the predictions. | Predictions remain the same under different resize/crop settings. | Predicting with different resize/crop settings |

H1 and H2 together would explain both observations: the model learned a shortcut (H1), and the internal evaluation could not reveal it because its data shared the same bias (H2). H3 and H4 are competing explanations that must be ruled out before H1 can be accepted.

**Limitation:** the colleagues' internal test data is not available. H2 can therefore only be argued from the model's behaviour, not proven directly.

### Order of the analysis

1. **Grad-CAM** (visual): where does the model look? → H1
2. **Controlled experiments** (visual and quantitative): remove the bird and swap the background (H1); change the bird's brightness (H3); change the resize/crop settings (H4)
3. **Conclusion:** which hypotheses are supported, and what this means for H2

Grad-CAM only shows where the model looks, not what causes its decision. The controlled experiments therefore carry the main evidence: they change one aspect of the image at a time and measure how the prediction changes. Occlusion sensitivity was considered as a second attribution method but not used. Hiding small patches cannot remove a background that fills most of the image, so it would add little beyond Grad-CAM, while the experiments can replace the whole background.

### Results

All experiments use the five customer images at the model's input resolution (resize to 256×256, centre crop to 224×224). The scripts are `step3_gradcam.py` and `step4_experiments.py`; all figures are in `results/`.

#### Method 1: Grad-CAM (visual)

**What we measure.** Grad-CAM produces a heatmap of the image regions that support the model's predicted class. It uses the activations and gradients of the last convolutional block (`layer4`, a 7×7 grid), which is upsampled to the image size. Red means important, blue means unimportant.

**How it tests the hypotheses.** If the model decides by the bird, the heat should concentrate on the bird. If it decides by the background (H1), the heat should spread onto the water or land.

**Result.** See `results/step3_gradcam.png`.

![Grad-CAM](results/step3_gradcam.png)

- In all five images the centre of the heatmap lies on or around the bird, so the model does not ignore the bird.
- The heat clearly extends beyond the bird: onto the water around the tern and the pelican, and onto the branches around the warbler.
- **Slaty-backed Gull (wrong):** the evidence for "landbird" lies on the lower half of the bird, which is the part in front of the brown scrub. The head and wings, seen against the grey sky, receive almost no heat.
- **Sooty Albatross (wrong):** the heat covers the bird and spreads onto the surrounding nest material and rock.

**Interpretation.** The model uses the bird together with its surroundings, and in the two failures the "landbird" evidence lies where land is visible behind or around the bird. This is consistent with H1, but only weak evidence: the 7×7 resolution cannot separate the bird's edge from the background next to it, and Grad-CAM shows where the model looks, not what causes its decision. The controlled experiments test the cause directly.

#### Method 2: Controlled experiments (visual and quantitative)

To change only the bird or only the background, the bird was separated from the background with a mask. The masks were created with a pre-trained Mask R-CNN (COCO class "bird") and checked visually (`results/masks_check.png`). In each experiment exactly one aspect of the image is changed, and the model's probability for "waterbird", P(waterbird), is compared before and after the change.

##### Test 1: Remove the bird (H1)

**What we measure.** The prediction for an image in which the bird has been erased and the gap filled with the surrounding background (OpenCV inpainting).

**How it tests the hypothesis.** If the model decides by the bird, removing it should change or weaken the prediction. If H1 is true, the background alone should produce the same answer.

**Result.** See `results/step4_test1_remove_bird.png`.

| Image | With bird | Bird removed | Same answer |
|---|---|---|---|
| Cape May Warbler | landbird (100%) | landbird (97%) | yes |
| Common Tern | waterbird (100%) | waterbird (98%) | yes |
| Slaty-backed Gull | landbird (99%) | landbird (100%) | yes |
| Sooty Albatross | landbird (100%) | landbird (100%) | yes |
| White Pelican | waterbird (100%) | waterbird (99%) | yes |

**Interpretation.** In all five images the model gives the same answer, with almost unchanged confidence, although no bird is visible. An empty lake is classified as "waterbird", an empty nest or scrubland as "landbird". The background alone is sufficient to produce the model's decision. **This supports H1.**

##### Test 2: Same bird, different background (H1)

**What we measure.** Each bird is cut out and pasted onto an empty land background (the albatross's nest, bird removed) and an empty water background (the pelican's lake, bird removed). The bird pixels are identical in both versions; only the background changes.

**How it tests the hypothesis.** If H1 is true, the prediction should follow the background. If the model decides by the bird, the background should make no difference.

**Result.** See `results/step4_test2_swap_images.png` and `results/step4_test2_swap_chart.png`.

| Bird (true class) | On land | On water |
|---|---|---|
| Cape May Warbler (landbird) | landbird (100%) | landbird (100%) |
| Common Tern (waterbird) | waterbird (100%) | waterbird (100%) |
| **Slaty-backed Gull** (waterbird) | **landbird (98%)** | **waterbird (99%)** |
| **Sooty Albatross** (waterbird) | **landbird (99%)** | **waterbird (97%)** |
| White Pelican (waterbird) | waterbird (100%) | waterbird (100%) |

![Background swap](results/step4_test2_swap_chart.png)

**Interpretation.** For the two misclassified birds, changing only the background flips the prediction completely, from about 99% landbird to 97–99% waterbird, with exactly the same bird pixels. For these birds the background determines the decision. The tern, pelican and warbler keep their correct label on both backgrounds, so the model has also learned features of these visually distinctive birds. **This supports H1 in a refined form:** the model combines bird and background, and the background decides whenever the bird itself is not recognised clearly, which is the case for the customer's gull and albatross.

##### Test 3: Brighter bird (H3)

**What we measure.** The prediction for the gull and the albatross when only the bird pixels are made twice as bright, compared with the original and with the same bird on water.

**How it tests the hypothesis.** If the model learned "white bird → waterbird" (H3), brightening the grey birds should flip them to waterbird.

**Result.** See `results/step4_test3_colour.png`.

| Bird | Original | Bird 2× brighter | Bird on water |
|---|---|---|---|
| Slaty-backed Gull | 0.01 | 0.06 | 0.99 |
| Sooty Albatross | 0.00 | 0.05 | 0.97 |

(values are P(waterbird))

**Interpretation.** Brightening the bird barely changes the prediction (both remain landbirds), while changing the background flips it. The colour of the bird does not explain the errors. **H3 is rejected.**

##### Test 4: Different resize and crop settings (H4)

**What we measure.** The prediction for each original image under three preprocessing settings.

**How it tests the hypothesis.** If the errors are caused by a preprocessing mismatch (H4), a different setting should change the predictions, in particular for the gull and the albatross.

**Result.** P(waterbird):

| Setting | Warbler | Tern | Gull | Albatross | Pelican |
|---|---|---|---|---|---|
| Resize 256×256, crop 224 (default) | 0.000 | 1.000 | 0.007 | 0.003 | 1.000 |
| Squash to 224×224 | 0.000 | 1.000 | 0.001 | 0.001 | 1.000 |
| Keep aspect ratio, crop 224 | 0.000 | 1.000 | 0.008 | 0.091 | 1.000 |

**Interpretation.** All predictions remain the same under every setting; the gull and albatross stay confidently misclassified. The errors are not caused by the preprocessing. **H4 is rejected.**

## Conclusion

| Hypothesis | Evidence | Verdict |
|---|---|---|
| **H1** Background shortcut | Grad-CAM: evidence extends onto the background, and the gull's "landbird" evidence lies where land is behind it. Test 1: the background alone reproduces 5/5 predictions. Test 2: the same gull and albatross flip from landbird to waterbird when only the background changes. | **Supported** |
| **H2** Biased internal evaluation | The model is correct whenever the background fits the class and fails only when it does not (Tests 1–2, step 2). Two errors in five images are very unlikely (≈1 in 458) at the reported accuracy. | **Consistent with all results** (argued, not proven) |
| **H3** Colour shortcut | Brightening the grey birds does not change the prediction (Test 3). | **Rejected** |
| **H4** Preprocessing mismatch | Three resize/crop settings give the same predictions (Test 4). | **Rejected** |

**Answer to the colleagues.** The model has learned a shortcut: water in the picture means "waterbird", land in the picture means "landbird". It does use the bird, and it recognises visually distinctive species such as the tern, the pelican and the warbler on any background. For birds it does not recognise clearly, however, the background decides. If the internal test images mostly showed birds on their typical background, the shortcut gives the right answer almost every time, which explains the 99% / 98% accuracy. The customer photographs waterbirds in natural situations on land (a gull flying over scrubland, an albatross on its nest), where the shortcut gives the wrong answer, and with more than 99% confidence.

### Limitations

- Only five customer images were analysed. The experiments show that the shortcut exists and causes these errors, but not how often it occurs in the customer's full data.
- Removing and pasting birds leaves visible artefacts (blurred regions, sharp edges). The effects are large and consistent across images, so they are unlikely to be caused by these artefacts alone.
- Grad-CAM has a coarse 7×7 resolution and only shows correlation; the causal evidence comes from the controlled experiments.
- The bird masks come from an automatic segmentation model and are approximate.
- H2 cannot be confirmed without the colleagues' internal test data.
