# Steel Ask-Back

An inspection assistant that names the defect in a steel surface photo, and **asks a question when it isn't sure**.

Major project (21CSP402L), Batch B1073: Saptak Bhattacharjee and Pranav Chaddha, SRM Institute of Science and Technology.

## Run it

**Windows:** install Python 3.10 or later, then double-click `run_app.bat`. The first run downloads the libraries and takes several minutes.

**Any system:**

```bash
pip install -r requirements.txt
streamlit run app.py
```

Trained models and sample images are included, so no training is needed.

## What it does

| Step | What happens | Method |
| --- | --- | --- |
| 1. Look | Classifies the photo into six defects | MobileNetV2 (Small CNN and EfficientNet-B0 for comparison) |
| 2. Admit doubt | Lists every defect still plausible, not just one | Conformal prediction |
| 3. Ask | Picks the question that best separates the shortlist, then updates | Information gain and Bayes' rule |
| 4. Coach | Says if the photo is too dark, too bright, blurred or grainy | Small network on image measurements |
| 5. Refuse | Says when the surface looks unlike its training images | Distance to nearest training features |
| 6. Explain | Shows where the model looked | Grad-CAM |

The app has five tabs: **Inspect**, **Challenge** (play against the model), **Study** (collect answers from people), **Results** and **History**.

## Results

Measured on 359 held-out NEU-DET images. "Mixed photos" are one third original and two thirds made dark, bright, blurred or grainy at random.

| Model | Accuracy | Macro F1 | Mixed photos | Size |
| --- | --- | --- | --- | --- |
| Small CNN (baseline) | 95.0% | 0.950 | 73.0% | 0.4 MB |
| MobileNetV2 | 98.3% | 0.983 | 80.3% | 9.2 MB |
| EfficientNet-B0 | 97.5% | 0.975 | 80.5% | 16.3 MB |
| MobileNetV2 (robust) | 98.6% | 0.986 | 87.1% | 9.2 MB |

- **Shortlist:** set to contain the true defect 95% of the time. On mixed photos it did so 93.8% of the time.
- **Asking:** the robust model was unsure on 29% of mixed photos. On those, simulated answers raised accuracy from 58% to 73%, or to 67% when the simulated person differed from our assumptions. The gain disappears when about 30% extra answers are wrong.
- **Choosing the question matters:** random questions reached only 65% instead of 73%, and needed more questions.
- **Unknown defects:** flagged 66% of new defect types from X-SDD, with 3% false alarms on original NEU-DET photos.
- **Repeat runs:** plain MobileNetV2 scored 98.3%, 98.3%, 98.9% with three random seeds.

## Limits to state in the report

- **The question results are simulated.** The yes-rates in `steelask/questions.py` are our own estimates from looking at sample images. Run the study below before claiming that asking helps real people.
- **Unknown-defect detection is weak on the same camera.** When one defect was left out of training, only 45% of it was flagged on average (crazing 0%, inclusion 7%, patches 39%, pitted surface 90%, rolled-in scale 90%, scratches 42%).
- **It does not transfer well to another camera.** On X-SDD, the robust model named only 10% of slag inclusions and 73% of scratches correctly.
- **Strong noise defeats it.** Accuracy is 31% at noise level 4.
- **Grad-CAM is a rough guide.** Its hottest point fell inside a marked defect box in 52% of images, against 36% for a random point.
- **The 95% target is approximate.** It assumes set-up and real photos are alike, and it covers the first shortlist, not the one after your answers.
- NEU-DET has no defect-free images, so the app cannot say that a surface is fine.
- This is a student prototype, not validated for real quality control.

## Run the user study

1. Ask at least 10 people to answer in the **Study** tab, each with a code such as P01. Get your guide's approval first, and don't collect names.
2. Run `python -m steelask.learn_questions` to replace the estimated yes-rates.
3. Run `calibrate` and `evaluate` again (below) and report the new results.

Collect the final evaluation answers from different people than the ones used in step 2.

## Train it again

1. Put NEU-DET in `data/NEU-DET/<defect>/` (300 images per folder, named like `crazing_1.jpg`), and X-SDD in `data/X-SDD/<defect>/`.
2. Run:

```bash
python -m steelask.train small_cnn
python -m steelask.train mobilenetv2
python -m steelask.train efficientnet_b0
python -m steelask.train mobilenetv2_robust
python -m steelask.calibrate
python -m steelask.evaluate
python -m pytest
```

For the left-out test, also run this once per defect: `python -m steelask.train mobilenetv2 --epochs 6 --exclude crazing --output leave_one_out/crazing`

**How the data is split:** consecutive NEU-DET images are often near-copies, so whole blocks of 30 go to one part: 900 train, 180 validation, 360 calibration and 359 test (one duplicate file removed).

## Files

```
app.py                      The app
steelask/questions.py       Choosing questions and using the answers
steelask/shortlist.py       Conformal shortlist
steelask/coach.py           Photo coach
steelask/engine.py          Puts the parts together, plus Grad-CAM
steelask/data.py            Split and simulated bad photos
steelask/train.py, calibrate.py, evaluate.py
tests/                      Automated tests
```

## Credits

- **NEU-DET:** K. Song and Y. Yan, Applied Surface Science 285, 2013. Check its terms before sharing the images.
- **X-SDD:** X. Feng, X. Gao and L. Luo, Symmetry 13(4), 2021.
- **Pretrained weights:** [timm](https://github.com/huggingface/pytorch-image-models).
- **Methods:** Grad-CAM (Selvaraju et al., 2017), MobileNetV2 (Sandler et al., 2018), EfficientNet (Tan and Le, 2019), conformal prediction (Vovk et al., 2005; Sadinle et al., 2019).
- Built with help from Claude (Anthropic). Follow your department's rules on declaring AI assistance.
