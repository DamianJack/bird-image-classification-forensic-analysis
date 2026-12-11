# bird-image-classification-forensic-analysis
analyze the deployable model performance and investigate the problems

## How to run

From the project folder, with the virtual environment active:

Place the supplied customer photos in `data/images/` before running the analysis.

```bash
pip install -r requirements.txt

python -m src.step1_load_and_predict   # load model + data/images, predict
python -m src.step2_find_issues        # patterns in the predictions
python -m src.make_masks               # bird masks (needed for step 4)
python -m src.step3_gradcam            # Grad-CAM heatmaps
python -m src.step4_experiments        # remove bird, swap background, colour, resize tests
```

Figures are saved in `results/`. The report is in `report.md`.
