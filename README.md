# Can one number trace a hand?

I revisited my BTech work on hand X-ray segmentation with a new experiment. If I keep every pixel at or above a certain brightness, can I catch a faint fingertip without picking up the background?

[![Compare a simulated hand with its predicted mask and move the brightness cutoff](demo/preview.png)](https://yash03x.github.io/hand-xray/)

[Try the demo](https://yash03x.github.io/hand-xray/). Click **Try 46** on **Neutral**. The brightness rule beats the U-Net there, 0.985 to 0.979. Switch to **Uneven light** and the rule drops to 0.741 while the U-Net scores 0.975.

I [drew the hand in code](handmask/phantom.py) and ran the trained model on each simulation. The chart shows mean Dice on 59 real X-rays. Any cutoff picked from that chart needs a fresh test set.

## 400 images, 400 masks, 375 pairs

The [CGMH archive](https://github.com/yaufan/Hand-X-ray-Segmentation-Database/tree/95067577f0d6121e85c31ea5b7b681b6be0c5db9) has two equal-sized folders. Sorting them and pairing by position gives just **32 matching names**. Joining by full filename left 25 unmatched files on each side. I excluded those files and checked the dimensions and binary masks of all 375 pairs.

I [split the data](results/pairing.json) into 252 training, 64 validation and 59 test images. I kept each of the 237 filename prefixes in one split. This can’t guarantee that different splits contain different people.

## How much did the cutoff matter?

I built a [368,649-parameter model](handmask/network.py) based on [U-Net](https://arxiv.org/abs/1505.04597). It downsamples four times and passes features across matching resolutions through skip connections. I fit each image into a 256 × 256 square, preserving its aspect ratio. The loss combines soft Dice and binary cross-entropy. Both the loss and the scores ignore padding.

I chose the [checkpoint](results/training.json) and both fixed cutoffs on validation data. [Otsu’s method](https://ieeexplore.ieee.org/document/4310076) picks a cutoff from each image’s histogram.

| Method | Mean Dice | Mean IoU |
| --- | ---: | ---: |
| Otsu per image | 0.7326 | 0.5810 |
| Brightness ≥ 46 | 0.8550 | 0.7781 |
| U-Net ≥ 0.50 | 0.9868 | 0.9741 |
| U-Net ≥ 0.33 | **0.9872** | **0.9749** |

Both scores average mask overlap across images. A perfect match scores 1. The [mean Dice gain](results/evaluation.json) over brightness ≥ 46 was 0.1322. A paired bootstrap resampling the 36 test groups 10,000 times gave a 95% interval of 0.0917 to 0.1799.

**What if I gave the brightness rule the answers?** I tried every cutoff against each test mask and kept the best one per image. That gives an [upper bound](handmask/evaluate.py) of **0.9623 mean Dice** for the rule “keep pixels at or above one cutoff” on these images. The frozen U-Net did better on all 59.

In a [brightness stress test](results/evaluation.json), I multiplied intensities by 1.45 and clipped them at 255. The fixed rule dropped to 0.543 mean Dice. The U-Net stayed at 0.987. This only tests a digital brightness change.

## How far can a little geometry go?

I had already seen the aggregate test scores when I designed this [exploratory follow-up](handmask/classical.py). For each image I took the median brightness of Otsu’s darker group and moved partway toward Otsu’s cutoff. I kept the largest connected region above that threshold and filled its holes. I tried ten fractions from 10% to 100% on validation. **20%** won.

I locked that fraction and scored the same 59 images once. The adaptive cutoff alone scored 0.9344 mean Dice. Cleanup raised it to **0.9616**. The [paired comparisons](results/classical.json) use the same group bootstrap as above.

| Comparison | Mean Dice gain | 95% interval |
| --- | ---: | ---: |
| Spatial rule over brightness ≥ 46 | 0.1065 | 0.0669 to 0.1530 |
| Spatial rule over its cutoff alone | 0.0271 | 0.0129 to 0.0435 |
| U-Net over the spatial rule | 0.0256 | 0.0207 to 0.0332 |

## Did I get lucky with one training seed?

I kept seed 73 in the demo and [repeated training](handmask/seed_study.py) with seeds 74 and 75. Changing the seed changes initialization, shuffling and augmentation. All three fits used the same split and 32 epochs. I picked each checkpoint by validation Dice at 0.50, then searched 0.01 through 0.99 on validation alone.

| Training seed | Epoch selected | Cutoff | Mean test Dice | Lowest test Dice |
| ---: | ---: | ---: | ---: | ---: |
| 73 | 32 | 0.33 | 0.98718 | 0.90801 |
| 74 | 18 | 0.51 | 0.98710 | 0.90346 |
| 75 | 17 | 0.40 | 0.98453 | 0.89095 |

Across [all three runs](results/seeds.json), mean Dice was 0.98627 with a sample standard deviation of 0.00151. That spread measures training variation on the same 59 images. It tells us little about performance on new patients or at another hospital.

[CGMH](https://github.com/yaufan/Hand-X-ray-Segmentation-Database/tree/95067577f0d6121e85c31ea5b7b681b6be0c5db9#data-description) produced the reference masks with image processing. They cover the whole hand and part of the forearm. This experiment measures agreement with those outlines on one dataset. It does not predict age or sex, locate individual bones or support clinical decisions.

## Would I crop the next model’s input this tightly?

A high Dice score can hide a missing edge. I drew the smallest rectangle around each prediction and counted how much of the *reference* mask fell inside it. The tight U-Net crops kept **99.84%** of the foreground on average, yet only **21 of 59** contained every reference pixel.

I tried one follow-up rule. Within each validation group I found the largest margin needed to include every reference pixel in every image. I then chose the smallest common margin covering at least 95% of groups, here 35 of 36. I froze a separate margin for each method. The table shows what happened on the original test split.

| Crop from | Tight crops with full coverage | Mean area kept | Margin | Padded crops with full coverage | Mean area kept |
| --- | ---: | ---: | ---: | ---: | ---: |
| Brightness | 33/59 | 82.36% | 22 px | 59/59 | 93.92% |
| Spatial rule | 2/59 | 49.76% | 37 px | 59/59 | 91.65% |
| U-Net | 21/59 | 50.03% | 36 px | 59/59 | 91.29% |

The margin left little room for savings. A rectangle around the reference itself would keep 50.36% on average. The area fractions use the valid image field, excluding the padding used to make it square. Margins are in pixels on the 256 × 256 working grid. Each [crop](handmask/crop.py) stops at the edge of the valid field. An empty prediction falls back to the whole image field, which [never happened on this test](results/crop.json).

I added this analysis after seeing the segmentation scores. A single reference pixel outside the crop counts as a miss. The labels come from image processing, so this strict check cannot say which misses matter for any downstream task. The 95% setting is an empirical choice on these validation groups, with no coverage guarantee on new data.

## Segment a local PNG

With [the Python dependencies](#run-it-locally) installed, try a simulated hand or supply a local 8-bit grayscale PNG. Each command creates a new directory and refuses to overwrite an existing one.

```sh
python -m handmask.segment --example faint --out private/faint
python -m handmask.segment --image private/input.png --out private/prediction
```

[The command](handmask/segment.py) runs offline on CPU. It writes a binary `mask.png` at the input dimensions and a `region.json` with the padded crop coordinates. It saves no copy of the input. Keep images and predictions in the ignored `private/` directory. The loader expects the same single-channel, 8-bit intensity convention as the training data. It rejects DICOM, color and 16-bit files.

Use the Python interface if the image is already in memory.

```python
from pathlib import Path
from handmask.segment import read_png, segment

image = read_png(Path("private/input.png"))
mask, box, report = segment(image)
region = image[box.slices]
```

The model works on the 256 × 256 grid used during training. I remove padding, resize the binary mask with nearest-neighbor interpolation and round crop bounds outward. A blank mask returns the full image field. The published overlap scores use the working grid. Resizing the prediction cannot recover detail lost during downsampling.

## Run it locally

Open [demo/index.html](demo/index.html) directly for the sliders. For a first run with Python 3.12, the included weights and simulations are enough. The sample command computes all three methods from scratch and prints their Dice scores.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m handmask.sample
python -m handmask.crop
python -m pytest -q
```

To reproduce the [results](results/evaluation.json) with the bundled weights, download the archive (about 770 MiB). Keep it and the processed images in the ignored `private/` directory.

```sh
mkdir -p private
rev=95067577f0d6121e85c31ea5b7b681b6be0c5db9
curl -fL "https://codeload.github.com/yaufan/Hand-X-ray-Segmentation-Database/zip/$rev" -o private/cgmh.zip
python -m handmask.data private/cgmh.zip
python -m handmask.evaluate
python -m handmask.classical
python -m handmask.crop --cache private --out runs/crop.json
python -m handmask.export --report runs/evaluation.json --out runs/data.js
```

[Data preparation](handmask/data.py) checks the revision and one checksum over the 375 sorted names and their paired PNG contents before writing the cache. To retrain a single model, run `python -m handmask.train` followed by `python -m handmask.evaluate --weights runs/weights.npz`.

To repeat the [three-seed study](handmask/seed_study.py), run `python -m handmask.seed_study --device mps`. This reuses the original weights for seed 73, fits 74 and 75 sequentially and saves the comparison to `runs/seed-study/seeds.json`. Add `--refit-original` to train all three. Use a fresh `--out` directory for each repeat. I trained on Apple Silicon and evaluated on CPU. You can also train with `--device cpu` or `--device cuda`. Results may vary across runs and devices.

The [CGMH license](docs/CGMH-LICENSE.txt) credits yaufan. The demo uses [DM Sans](https://github.com/googlefonts/dm-fonts) under the [SIL Open Font License 1.1](demo/dm-sans-LICENSE.txt).
