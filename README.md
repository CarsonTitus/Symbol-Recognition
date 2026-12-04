# Symbol Recognition CNN

CS471 Artificial Intelligence final project. This repo trains a CNN (convolutional neural network) that looks at a close-up image and names the **outline shape of the main thing in it**, whether that thing is drawn, painted, printed or a real object (a ball is an ellipse; a kite or a window is a quadrilateral). Each image gets one of four labels:

| Output | Meaning | Examples |
|---|---|---|
| `unknown_symbol` | anything that is not one of the three shapes, including no shape at all | star, arrow, hexagon, zigzag; blank card, wall, carpet, a plant |
| `triangle` | a triangle | drawn triangle, yield sign, any triangle type |
| `quadrilateral` | any 4-sided shape | square, rectangle, diamond, kite, window, card |
| `ellipse` | a circle or oval | drawn circle, ball, plate, clock |

The classes were revised from three (no symbol / unknown / triangle) to these four on 2026-11-20, with the course's permission to revise the scope. There is no separate "no symbol" output: a blank card is simply "not one of the three shapes".

It is "Step 2" of a two-step idea: Step 1 finds a mark, Step 2 (this CNN) names it. In the phone demo app, the user's aiming box stands in for Step 1. How we got here (what we tried before this model, and why): [`docs/approach.md`](docs/approach.md). The full project brief is in [`CLAUDE.md`](CLAUDE.md).

## Results (current model)

The model now handles real objects, cluttered scenes and real traffic signs, not only clean drawings. These are validation scores with the 0.6 confidence threshold (below), from the run `20261202-101416_stage_a_signs_v2`.

| Measure | Result |
|---|---|
| Validation accuracy (12,034 images: drawings, real-object photos, traffic signs) | **98.9%** |
| Validation reward | **99.3%** of the best possible |
| Drawings on cluttered real photos (`val_busy`, 2,000 images) | **99.2%** |
| Real triangle traffic signs (165 photos of signs never seen in training) | **99.4%** |
| Speed on the Pixel 9 Pro XL (live camera, offline) | about **10–20 ms** per frame |

<p>
<img src="results/latest/confusion_matrix_val.png" alt="Confusion matrix of the current model on validation images" width="420">
</p>

**These are still validation scores on public data.** The honest **test** score comes from our own photos, which we're collecting next (Stage B). Current plots: [`results/latest/`](results/latest/).

### What changed since the Lesson 36 checkpoint

At the checkpoint the model had only seen clean drawings, so on the phone it failed as soon as anything else was in the box. Two rounds of training fixed the biggest gaps:

1. **Clutter and real objects** ([`docs/clutter_training.md`](docs/clutter_training.md)): real photos from Google Open Images (balls, plates, phones, TVs, plants, hands), and 60% of the drawings pasted onto real photos, often on a "notecard" with its edges in view.
2. **Real-world triangles** ([`docs/traffic_signs.md`](docs/traffic_signs.md)): photos of German traffic signs. Warning and yield signs are triangles, round signs are ellipses, the "priority road" diamond is a quadrilateral.

| Check | Checkpoint model | Current model |
|---|---|---|
| Drawings on cluttered real photos (`val_busy`) | 65.3% | **99.2%** |
| Real round objects (Open Images balls, plates, coins...) | 39% | **95%** |
| Real 4-sided objects (Open Images phones, TVs, frames...) | 26% | **88%** |
| Real triangle traffic signs | not trained on (47% after the clutter round) | **99.4%** |
| Clean drawings | 99.4% | 99.5% |
| Phone: a round bottle bottom | unknown | **ellipse** |

The phone app also gained a **collect mode** for building our own dataset (see the phone section below).

### Phone demo: an off-the-shelf detector vs our CNN

A general object detector (YOLO) finds the keyboard and mouse, but has no "triangle" category: it never sees the triangle drawn on the card, and calls the notepad a "book". Our CNN names the drawn shape, and the outline of real objects.

<img src="results/phone_demo/slide_yolo_vs_cnn.jpg" alt="YOLO misses the drawn triangle; our CNN names it" width="820">

<img src="results/phone_demo/slide_cnn_real_world.jpg" alt="Our CNN on a bottle bottom, a monitor, a triangle on a cluttered desk and a watch" width="820">

Every screenshot, including two mistakes (two shapes in one box), is described in [`results/phone_demo/`](results/phone_demo/).

### Training charts

The same charts TensorBoard shows live during training (`tensorboard --logdir runs`), saved as pictures.

**Reward convergence** (current model). The average reward per validation image after each epoch (one full pass over the training images), scored with our reward rubric. The dashed line is the best possible score. The dotted line marks where the whole network starts learning ("finetune"); before that, only the new final layer learns. It climbs quickly, then levels off just under the maximum.

<img src="results/latest/reward_convergence.png" alt="Reward convergence graph" width="620">

**Loss and accuracy, training vs validation** (current model). Loss measures how wrong the guesses are (lower is better). The training and validation lines stay close together, so the model is learning general shapes rather than memorizing its training images ("overfitting"). Validation scores slightly higher than training because training images are deliberately distorted and pasted onto busy backgrounds (below), which makes them harder.

<img src="results/latest/training_curves.png" alt="Loss and accuracy per epoch" width="820">

**Learning curve** (checkpoint model, drawings only). Accuracy and reward when training on 10%, 25%, 50% and 100% of the training images. Every size clears the 90% target; past 50%, more drawings of the same kind barely help. This is why the next gains came from *new kinds* of images (clutter, real objects, signs) rather than more drawings.

<img src="results/lesson36/learning_curve_val.png" alt="Learning curve" width="620">

**What the model sees** (checkpoint model). One real training batch. Each image is randomly rotated, tilted, blurred, given noise, made thicker or thinner, or partly covered by colored blocks ("augmentation"), so the model copes with messy real photos. The current model also pastes most drawings onto real photos.

<img src="results/lesson36/what_the_model_sees.jpg" alt="A training batch after augmentation" width="820">

**Most confident mistakes** (checkpoint model). The validation images the model got wrong while being most sure of itself. Many are bad labels in the public data rather than real model failures: a single line labeled "quadrilateral," a scribbled word labeled "ellipse." Most of the rest come out as "unknown," the safe kind of mistake. The current model's worst mistakes are mostly real photos whose outline is unclear (food on a plate, a framed picture on a table). That gallery isn't included here because some of those public photos show people.

<img src="results/lesson36/error_gallery_val.jpg" alt="Most confident mistakes on validation images" width="820">

The checkpoint's full results are kept in [`results/lesson36/`](results/lesson36/).

## Setup

You need Python **3.11 or 3.12** and `git`. PyTorch is installed **separately** from `requirements.txt` because the right build depends on whether the computer has an NVIDIA GPU. Data and trained models are **not** in git: the scripts below download and build them, and the trained models can also be [downloaded ready-made](#use-the-trained-model-no-training-needed).

### Linux or macOS (bash)

Install `uv` (a fast Python package tool; it can download Python 3.12 without `sudo`), one time:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Make `uv` findable, now and in every future terminal:

```bash
export PATH="$HOME/.local/bin:$PATH"
```

```bash
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
```

Get the code and create the virtual environment (a private folder of packages for this project):

```bash
git clone https://github.com/CarsonTitus/Symbol-Recognition.git
```

```bash
cd Symbol-Recognition
```

```bash
uv venv --python 3.12 .venv
```

```bash
source .venv/bin/activate
```

Install PyTorch. **With an NVIDIA GPU (Linux):** the default package includes CUDA (NVIDIA's GPU platform) support:

```bash
uv pip install torch torchvision
```

**Without an NVIDIA GPU:** use the smaller CPU-only build (on a Mac, the plain command above also works and includes Apple-GPU support):

```bash
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Then the rest of the packages, and a check of the machine:

```bash
uv pip install -r requirements.txt
```

```bash
python scripts/check_env.py --download-weights
```

It lists the Python and PyTorch versions and any GPUs, downloads the pretrained MobileNetV3 weights, and ends with `All checks passed.`

**Every new terminal:** `cd Symbol-Recognition` then `source .venv/bin/activate` before running anything. The prompt starts with `(.venv)` when it's active.

### Windows (PowerShell)

Install `uv` (one time):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Close and reopen PowerShell, then:

```powershell
git clone https://github.com/CarsonTitus/Symbol-Recognition.git
```

```powershell
cd Symbol-Recognition
```

```powershell
uv venv --python 3.12 .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

If `Activate.ps1` is blocked ("running scripts is disabled"), run this once, then activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Install PyTorch. Without an NVIDIA GPU, use the CPU build:

```powershell
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

With an NVIDIA GPU, get the command from https://pytorch.org/get-started/locally/ (*Stable → Windows → Pip → newest CUDA*) and put `uv` in front of `pip`.

```powershell
uv pip install -r requirements.txt
```

```powershell
python scripts/check_env.py --download-weights
```

The commands in the rest of this README are the same in PowerShell; use `\` instead of `/` in file paths if you prefer. Without an NVIDIA GPU, add `--device cpu` to the training and evaluation commands (training is much slower on a CPU, so use `--limit-per-class` and `--data-fraction` for trial runs).

## Use the trained model (no training needed)

The trained models are published as a GitHub release: [**Trained models (2026-12-04, final)**](https://github.com/CarsonTitus/Symbol-Recognition/releases/tag/models-2026-12-04).

| File | What |
|---|---|
| `symbolcnn_final.pt` | the final model (results above) |
| `baseline_tiny_cnn.pt` | the baseline: a tiny CNN trained from scratch |
| `symbolcnn_lesson36.pt` | the model submitted for the Lesson 36 checkpoint |
| `symbolcnn_final.tflite` + `labels.txt` + `model_info.json` | the final model for the phone app |

After the setup above, download the final model into a run folder and classify a photo:

```bash
mkdir -p runs/downloaded_final
```

```bash
curl -L -o runs/downloaded_final/best.pt https://github.com/CarsonTitus/Symbol-Recognition/releases/download/models-2026-12-04/symbolcnn_final.pt
```

```bash
python scripts/predict.py --run runs/downloaded_final --image path/to/photo.jpg --device cpu
```

In PowerShell, use `mkdir runs\downloaded_final` and `curl.exe` instead of `curl`. The `.pt` file holds the class names and settings too, so nothing else is needed. The same run folder works with `evaluate.py --run runs/downloaded_final` once the data is built (below). The scripts load these files in PyTorch's safe mode (`weights_only=True`), which reads only numbers and text, never code.

## Run the tests

```bash
pytest
```

57 tests, about 40 seconds. For example: `tests/test_reward.py` proves the reward math matches the submitted rubric; `tests/test_prepare_data.py` checks that no drawer lands in two splits and that public data never reaches the test set; `tests/test_training.py` runs a tiny training on the CPU and checks the busy backgrounds. None of them need the internet or a GPU.

## Download the public datasets

```bash
python scripts/download_public.py
```

This downloads about 4 GB into `data/raw_public/` (which git ignores). Most of it is the Open Images photos, which take the longest; everything else takes a few minutes:

| Folder | Dataset | What |
|---|---|---|
| `hds/` | Hand-Drawn Shapes | 27,292 drawings by 37 people: triangle, rectangle, ellipse, other |
| `quickdraw/` | Google Quick, Draw! | the first 3,000 doodles of 12 shape categories (only that part of each file is downloaded) |
| `hf_geometric_shapes/` | Hugging Face `0-ma/geometric-shapes` | synthetic images; the "text only, no shape" ones become blank-background examples of `unknown_symbol` |
| `kaggle/` | two Kaggle datasets | needs a Kaggle API token (below); skipped without one |
| `open_images/` | Google Open Images | about 11,000 real photos (3.4 GB): object crops (balls, phones, plants...) and busy backgrounds for the drawings |
| `gtsrb/` | German Traffic Sign Recognition Benchmark | about 39,000 real sign photos (225 MB); about 2,800 are used: triangle warning and yield signs, round signs (ellipse), diamond signs (quadrilateral) |

Running it again skips anything already downloaded. Use `--force` to download again, and `--sources hds quickdraw` to choose specific datasets. Which datasets and categories are used, and which of our classes each maps to, is set under `public_data:` in `configs/default.yaml`.

### Kaggle API token

1. Sign in at https://www.kaggle.com (free account).
2. Go to https://www.kaggle.com/settings/api, then **Generate New Token**, and copy the token.
3. Save it (paste the token between the quotes):

```bash
mkdir -p ~/.kaggle
```

```bash
echo "PASTE_TOKEN_HERE" > ~/.kaggle/access_token
```

```bash
chmod 600 ~/.kaggle/access_token
```

`chmod 600` makes the file readable only by you. **Never commit the token or paste it into chat.** Then:

```bash
python scripts/download_public.py --sources kaggle
```

## Build the training folders

```bash
python scripts/prepare_data.py
```

This sorts every downloaded image (and our own photos, once there are some in `data/raw_own/`) into `data/processed/{train,val,test}/<class>/` (one folder per output above) as 224×224 RGB images, and writes `data/processed/manifest.csv`. It makes about 84,000 images, takes about a minute on our training computer (`--workers 40`), and uses about 2 GB of disk. It also saves the background photos used for busy backgrounds, and builds `val_busy/` and `test_busy/`, fixed sets of 2,000 drawings each on cluttered photos for checking how well the model ignores clutter.

- Public data is split **70% train / 15% validation / 15% test** (about 56,000 / 12,000 / 12,000 images). Groups stay together: all drawings by one person, all crops of one photo, all frames of one traffic sign. So no near-copy of a test image is ever trained on.
- **The test slice is locked away.** Training never sees it, and validation (not test) picks the best epoch. It is scored once, at the end.
- **Our own phone photos are a separate test-only set, `test_own/`**, never trained on: a new camera and new people.
- Photos marked `novel_shape` in `metadata.csv` go only to `test_novel_shapes/`.
- It rebuilds `data/processed/` from scratch each time, and the same seed gives the same split.
- `--limit-per-class 200` makes a small version for quick trial runs.

How to add our photos and fill in `metadata.csv`: see [`data/README.md`](data/README.md).

## Train the model

```bash
python scripts/train.py --config configs/stage_a.yaml --device cuda:0
```

This trains the pretrained MobileNetV3 on `data/processed/train` and checks it on `data/processed/val` after every epoch. Each run gets its own folder, `runs/<date-time>_<name>/`, containing:

| File | What |
|---|---|
| `config.yaml` | the exact settings used |
| `metrics.csv` | one row per epoch: losses, accuracies, **validation reward** and **reward % of max**, learning rate, time |
| `best.pt` / `last.pt` | the model with the best validation reward so far / the latest model |
| `what_the_model_sees.png` | the first training batch after augmentation |
| `tensorboard/` | data for the live charts (below) |

Training stops early if the validation reward hasn't improved for 5 epochs. Press **Ctrl+C** to stop at any time; `best.pt` is kept.

Useful variations:

- `--device cuda:1`: use a second GPU, if the computer has one.
- `--data-fraction 0.25`: train on 25% of the training data (learning-curve runs).
- `--model tiny_cnn`: the small from-scratch CNN, for comparison.
- `--device cpu --max-batches 5`: a quick check that everything runs, on any machine.

### Watch it train (TensorBoard)

Open a **second terminal** while training runs:

```bash
cd Symbol-Recognition
```

```bash
source .venv/bin/activate
```

```bash
tensorboard --logdir runs
```

Then open **http://localhost:6006** in a web browser on the same computer. It refreshes every 30 seconds.

- **Scalars** (or **Time Series**): `loss` and `accuracy` (train vs val), `reward/val_average` (the reward convergence graph), `reward/val_percent_of_max`, `learning_rate`.
- **Images**: `train/what_the_model_sees` is a snapshot of the exact batch being trained on, taken every 200 batches. `val/most_confident_mistakes` shows the validation images the model gets most confidently wrong, after every epoch.

Press Ctrl+C in that terminal to stop TensorBoard; training is unaffected.

## Evaluate the model

```bash
python scripts/evaluate.py --run runs/<run folder> --split val --device cuda:0
```

This prints the accuracy, the confusion matrix, the average reward and precision/recall/F1 per class, both without and with the confidence threshold. It saves everything (confusion matrix PNG/CSV, per-class table, every prediction, an error gallery of the worst mistakes) in `runs/<run>/eval/<split>/`, plus the reward convergence graph and training curves in `runs/<run>/eval/`.

- `--split test`: the honest final score, on the locked-away public test slice (about 12,000 images).
- `--split test_busy`: test drawings on cluttered test photos.
- `--split test_own`: our own phone photos (a new camera and new people).
- `--split test_novel_shapes`: shapes never seen in training. It reports how many were (correctly) called `unknown_symbol`.

## Learning curve (different dataset sizes)

```bash
python scripts/learning_curve.py --devices cuda:0 cuda:1
```

This trains the model four times, on 10%, 25%, 50% and 100% of the training data, sharing the runs between the listed GPUs (give one, e.g. `--devices cuda:0`, if there is only one), then scores each one. The results go in `runs/<date-time>_learning_curve/learning_curve_val.csv` and `.png`. It takes about 30 minutes on our training computer (below) and needs nobody at the keyboard. To re-score finished runs on our own photos later, without retraining:

```bash
python scripts/learning_curve.py --from runs/<date-time>_learning_curve --split test
```

## Classify a photo (the demo)

```bash
python scripts/predict.py --run latest --image path/to/card_photo.jpg
```

`--run latest` uses the newest finished training run in `runs/`; you can also give a run folder. `--image` takes one or more files and/or folders. Each photo gets one line:

```
card_photo.jpg -> triangle (92.0%)   [unknown_symbol 2.6% | triangle 92.0% | quadrilateral 2.9% | ellipse 2.5%]
```

- **Crop the photo first** so the card or object fills most of the frame. The model names the outline of the *main* thing in the image.
- If the top probability is below the confidence threshold (60%), the answer becomes `unknown_symbol` and the line says `unsure`. `--threshold 0` switches this off.
- Confidence tops out around 92–94%, never 100%. That is on purpose: training uses "label smoothing" so the model never becomes over-confident.
- Add `--device cpu` on a laptop without an NVIDIA GPU. It takes well under a second per photo.

These commands are the same in PowerShell; just use `\` instead of `/` in file paths if you prefer.

## Run the model on the phone (Android demo app)

The `android/` folder is a small app for the Pixel: point the camera at a shape, keep it inside the white box, and the answer (e.g. **TRIANGLE 91%**) appears live at the bottom. Everything runs on the phone, offline. The answer only changes when the same answer shows up in 3 of the last 5 frames, so it doesn't flicker.

**1. One-time setup: the export environment.** The converter (`litert-torch`) needs an older PyTorch than training, so it gets its own environment:

```bash
uv venv --python 3.12 .venv-export
```

```bash
VIRTUAL_ENV=.venv-export uv pip install "torch<2.15" torchvision --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
```

```bash
VIRTUAL_ENV=.venv-export uv pip install litert-torch timm pyyaml numpy pillow albumentations opencv-python-headless pandas
```

```bash
VIRTUAL_ENV=.venv-export uv pip install --no-deps -e .
```

**2. Export the model** (after every training run you want on the phone):

```bash
.venv-export/bin/python scripts/export_tflite.py --run latest --android
```

This converts `best.pt` into `symbolcnn.tflite` (TFLite, now called LiteRT: Google's format for AI on phones), checks it gives the same answers as PyTorch on 100 validation images, and copies it into `android/app/src/main/assets/`. The model file is not in git, so this step is needed before the first build.

**3. Build and install.** Plug in the Pixel with USB debugging on (Settings → About phone → tap Build number 7 times, then Developer options → USB debugging). Either open the `android/` folder in Android Studio and press the green Run button, or:

```bash
cd android
```

```bash
JAVA_HOME=~/.local/opt/android-studio/jbr ./gradlew installDebug
```

The first build downloads Gradle and the libraries (a few minutes).

**Tips:** fill most of the box with the shape; hold steady for a moment. The bottom line shows every class probability and how many milliseconds the model took per frame.

**Collect mode (building our own dataset).** Turn on the **Collect** switch at the top and enter a drawer ID (who drew the shape, e.g. `D01`; for real objects, who took the photo). Aim, then tap what the thing **really** is: *Triangle*, *Quad*, *Ellipse* or *Unknown*. The app saves exactly the picture inside the box, plus a `metadata.csv` row. To copy everything to the computer and add it to `data/raw_own/`:

```bash
adb pull /sdcard/Android/data/edu.cs471.symbolcnn/files/collect data/incoming/
```

```bash
python scripts/import_collected.py data/incoming/collect
```

Photos from another phone, sorted into `triangle/`, `quadrilateral/`, `ellipse/` and `unknown_symbol/` folders, are added the same way with `--drawer-id D02 --notes iphone`. Then rebuild the data with `python scripts/prepare_data.py`.

## Settings

All settings live in [`configs/`](configs/):

- `default.yaml`: classes, reward matrix, confidence threshold (0.6), image size and training hyperparameters.
- `stage_a.yaml` / `stage_b.yaml`: change only what differs for each training stage.

Change a setting in the YAML file, not in the Python code. Each training run saves a copy of its exact settings in `runs/<timestamp>_<name>/config.yaml`.

### Reward matrix (from the revised scope)

| True \ Predicted | unknown_symbol | triangle | quadrilateral | ellipse |
|---|---|---|---|---|
| unknown_symbol | **0.5** | 0.0 | 0.0 | 0.0 |
| triangle | 0.5 | **1.0** | 0.0 | 0.0 |
| quadrilateral | 0.5 | 0.0 | **1.0** | 0.0 |
| ellipse | 0.5 | 0.0 | 0.0 | **1.0** |

In words: naming the right shape earns +1; "unknown / cannot identify" earns +0.5; anything wrong (naming the wrong shape, or naming a shape when there isn't one) earns 0. Results report the average reward and the **reward as a percentage of the best possible**, because a correct `unknown_symbol` can only earn 0.5.

## Hardware used for training

All results in this repo were produced on the lab's tower PC:

| Part | Details |
|---|---|
| CPU | AMD EPYC 7443P, 24 cores / 48 threads |
| GPU | 2× NVIDIA RTX 4000 Ada Generation, 20 GB VRAM (GPU memory) each |
| RAM | 256 GB |
| Software | Ubuntu Linux, Python 3.12 (via `uv`), PyTorch 2.15 with CUDA |

On it, one full Stage A training run takes about 25 minutes on one GPU, the learning curve about 30 minutes using both GPUs, and the model classifies an image in a few milliseconds.

None of this is required: a laptop with any NVIDIA GPU trains the model in under an hour, and `predict.py` runs on any CPU.

## Repository layout

```
configs/            settings files (YAML)
data/               datasets: NOT in git except README.md and SOURCES.md
src/symbolcnn/      project code: config, reward, utils, imageprep, datasets, models, metrics, plots
docs/               approach, Lesson 36 progress summary, scope revision, clutter and traffic-sign write-ups
scripts/            command-line tools: check_env, download_public, prepare_data, train, evaluate,
                    learning_curve, predict, export_tflite, import_collected
android/            the phone demo app (Kotlin, CameraX, LiteRT)
tests/              pytest unit tests
results/            plots for the presentation: lesson36/ (checkpoint), clutter/, latest/ (current
                    model), phone_demo/ (phone screenshots)
runs/               one folder per training run: NOT in git
```

## Progress

### Lesson 36 checkpoint (done)

The written progress summary is in [`docs/progress_lesson36.md`](docs/progress_lesson36.md); its plots are in `results/lesson36/`.

- [x] Repo structure, README, requirements; environment verified on the training computer
- [x] `reward.py` with passing unit tests
- [x] `download_public.py` and `prepare_data.py` (drawer-based split, manifest, 224×224 images); licenses in `data/SOURCES.md`
- [x] `train.py` Stage A on the GPU (4 classes), `evaluate.py`, `learning_curve.py` (10/25/50/100%)
- [x] `predict.py` terminal demo
- [x] Phone demo: `export_tflite.py` and the Android app (`android/`), live on the Pixel 9 Pro XL

### Since the checkpoint

- [x] Clutter: busy backgrounds and the `val_busy` check set ([`docs/clutter_training.md`](docs/clutter_training.md))
- [x] Real-object photos from Open Images
- [x] Real-world triangles from traffic signs ([`docs/traffic_signs.md`](docs/traffic_signs.md))
- [x] Collect mode in the phone app, and `import_collected.py`
- [x] Phone demo screenshots: YOLO vs our CNN ([`results/phone_demo/`](results/phone_demo/))
- [x] Trained models published as a [GitHub release](https://github.com/CarsonTitus/Symbol-Recognition/releases/tag/models-2026-12-04)

### Still to do (Lesson 41 final)

- [ ] Our own photos: at least 300 per class from at least 5 different people (the only test set)
- [ ] Never-seen-shapes test set (hearts, the letter "A", lightning bolts)
- [ ] Stage B fine-tune on our photos, with a before/after comparison
- [ ] Test-set score (target: 90% accuracy), confidence threshold chosen from precision-recall curves
- [ ] Final plots, error gallery and a write-up of what failures mean for an operator

## Data credits

- Hand-drawn Shapes (HDS) Dataset © 2022 by Francois Robert, licensed under CC BY 4.0.
- Quick, Draw! data made available by Google, Inc. under CC BY 4.0.
- Geometric Shapes Dataset (`0-ma/geometric-shapes`), MIT license.
- Geometric Shapes Mathematics (Kaggle, Moch. Galang Rivaldo) and Four Shapes (Kaggle, smeschke), both CC0 1.0.
- Open Images (Google): annotations CC BY 4.0; photos by their Flickr authors, CC BY 2.0 (credits in `data/raw_public/open_images/attribution.csv`).
- GTSRB traffic signs: Stallkamp, Schlipsing, Salmen and Igel, "The German Traffic Sign Recognition Benchmark: A multi-class classification competition," IJCNN 2011.
- Other dataset licenses: see [`data/SOURCES.md`](data/SOURCES.md).
