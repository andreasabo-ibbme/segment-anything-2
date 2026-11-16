# DLC training-data augmentation pipeline

Generates background-augmented training images for a DeepLabCut (DLC) hand-keypoint model (EDS study — thumb / fifth-finger tracking) by using SAM 2 to cut the hand out of labeled frames and composite it onto new backgrounds. All scripts live in this folder and are meant to be **run from inside `notebooks/`** (checkpoint paths are relative: `../checkpoints/...`, and each driver script does a bare `import <name>_utils`).

Two "flavors" of this pipeline have been run historically — a **FifthFinger** project and a **Thumb** project (current branch: `isolate_thumb`) — each with its own input/output paths and background-image pool. The path constants at the top of every script need to be pointed at the right project before running; there's no CLI/config-file layer, just edit the constants.

## Prerequisites

- `pip install -e ".[demo]"` from repo root (installs SAM2 + jupyter/matplotlib/opencv).
- `icecream` and `pandas` (used throughout, not in `setup.py` — `pip install icecream pandas` if missing).
- `checkpoints/sam2_hiera_large.pt` downloaded (`cd checkpoints && ./download_ckpts.sh`) — the extraction scripts hardcode the **large** model (`sam2_hiera_l.yaml`).
- A GPU (`device="cuda"` is hardcoded in the predictor setup).

## Directory shapes

**Input** (raw output of DLC's labeling GUI, one folder per video/participant/view):
```
<prefix><video>__<participant>__<view>/
  imgNNN.png
  CollectedData_combined_scorer.csv   # DLC labels, if USE_DLC_LABELS=True
  pts_for_SAM.csv                     # manual click points, if USE_DLC_LABELS=False (from step 1)
```

**After mask extraction** (step 2 output — prefix stripped from folder name):
```
<video>__<participant>__<view>/
  imgNNN.png                       # copy of the original frame
  mask_data/imgNNN.npy             # extracted mask array
  mask_images/imgNNN-all_masks.png # first frame only: 3 candidate masks + pixel counts, for manual review
  mask_images/imgNNN-mask_<id>.png # final selected mask overlay
```

**After background compositing** (step 5 output — the actual DLC training data):
```
<video_folder>/
  imgNNN/
    <bg_name>_<gamma>.png   # NUM_IMAGES_TO_GENERATE per source frame, one per random background
```

## Step 1 — label prompt points: `label_points_for_sam.py`

Only needed if you're **not** using existing DLC labels as SAM prompts (`USE_DLC_LABELS=False` downstream).

Interactive OpenCV click tool. For every subfolder under `input_folder` matching the `andrea*` glob, it opens the first `.png` in a window; left-click on the hand to drop prompt points (each click is drawn on the image live), press any key when done to close and move to the next folder. Points are written to `pts_for_SAM.csv` (`x,y` columns) in that same subfolder.

- Edit `IMAGE` (unused sample) and `input_folder` at the bottom before running, plus the `andrea*` prefix in `process_all` if your folders use a different one.
- `FORCE_REPROCESS = False` — folders that already have a `pts_for_SAM.csv` are skipped, so it's safe to re-run to pick up newly-added folders. Set `True` to redo everything.
- This script was written for Windows paths (`N:\...`) — it's normally run on a Windows machine (where the labeling happens) before the data is moved to the Linux box for the GPU steps.

```bash
python label_points_for_sam.py
```

## Step 2 — extract masks: `extract_masks.py` (driver) + `mask_extraction_utils.py` (logic)

Runs `SAM2ImagePredictor` (large model, `max_hole_area=20`) over every image in every input folder, using the step-1 points (or DLC labels) as positive point prompts.

Edit at the top of `extract_masks.py`:
- `INPUT_IMAGE_FOLDER`, `OUTPUT_FOLDER` — point at the current project (FifthFinger vs Thumb).
- `FOLDER_PREFIX` — must match the actual prefix on your input folders (`"andrea-"` by default; historically also `"andrea_new-"`). Only folders matching `<FOLDER_PREFIX>*` are picked up, and the prefix is stripped from the output folder name.
- `USE_DLC_LABELS` — `True` reads points from the DLC `*scorer.csv` (all keypoints, positive labels); `False` reads `pts_for_SAM.csv` from step 1.

```bash
python extract_masks.py
```

Behavior per folder, per image (in `glob.glob` order — i.e. roughly consecutive video frames):
1. Predicts 3 candidate masks (`multimask_output=True`), sorted best-score-first.
2. **First image in the folder**: saves a combined preview of all 3 candidates with pixel counts to `mask_images/<img>-all_masks.png`. If `select_largest=True` (the default passed from `extract_masks.py`), the mask with the most pixels is auto-selected. If `False`, it **blocks on `input()` in the terminal** asking `"Which mask to select? 0-indexed"` — open the just-saved `-all_masks.png` in another viewer to decide.
3. **Every later image in the same folder**: skips the prompt entirely and picks whichever of the 3 candidates has a pixel count closest to the previous frame's selected mask (a temporal-consistency heuristic — it assumes frames in one folder are visually similar). If a folder mixes unrelated shots, this heuristic can pick the wrong mask; there's no override besides deleting output and rerunning.
4. Refines the chosen mask with one more `predict()` call using its logits as `mask_input`, then saves `mask_data/<img>.npy`, `mask_images/<img>-mask_<id>.png`, and copies the source image into the output folder.

**Resumable**: images whose output PNG already exists in the output folder are skipped. To redo a folder from scratch (e.g. bad temporal picks), delete its output subfolder first.

## Step 3 — purge bad detections: `delete_empty_mask_bg.py` (driver) + `clean_up_mask_utils.py` (logic)

Re-runs the same SAM2 detection as step 2 (same model/points), but this time only to **find frames where detection failed** (`mask_pixels < 100`) and delete the corresponding **already-generated background composites** from step 5's output tree. It does not touch step 2's `mask_data`/`mask_images` output.

⚠️ **Run this after step 5 (`generate_all_images.py`), not before** — it deletes from `bg_folder = BG_FOLDER/<video_folder>`, which is step 5's output layout (`<video_folder>/<img_base>/...`). If that folder doesn't exist yet for a given frame, the delete is a silent no-op (wrapped in `try/except`).

Edit at the top of `delete_empty_mask_bg.py`:
- `INPUT_IMAGE_FOLDER` — same raw input as step 2.
- `FOLDER_PREFIX` — e.g. `"andrea_new-"`.
- `BG_FOLDER` — step 5's `OUTPUT_FOLDER` for this project.

```bash
python delete_empty_mask_bg.py
```

Whenever a frame's mask is under 100px, it prints `"CANNOT DETECT in: <path>"` via `icecream` and `shutil.rmtree`s that frame's composite folder, then resets the temporal-consistency tracker so the *next* frame in that video re-triggers the largest-mask heuristic instead of comparing against a bad prior mask.

## Step 4 — prep background images: `trim_backgrounds.py`

Standalone, run once per background photo batch (no dependency on masks). Resizes every image in `BACKGROUND_IN` by `scale_factor=1.275` then center-bottom-crops to `OUTPUT_SIZE=(1920, 1080)`, writing to `BACKGROUND_OUT`.

Edit `BACKGROUND_IN` / `BACKGROUND_OUT` at the top; leave `IMAGES_TO_EDIT = None` to process the whole input folder, or set it to a specific filename list to redo just a few.

```bash
python trim_backgrounds.py
```

Can run any time before step 5 (order relative to steps 1–3 doesn't matter).

## Step 5 — composite onto new backgrounds: `generate_all_images.py` (batch) / `generate_images.py` (single-image tuning helper)

`generate_image_utils.py` holds the shared compositing logic: `adjust_gamma(image, gamma)` (LUT-based gamma correction) and `apply_mask(image, bg, mask, fg_gamma)` (`hand*mask` gamma-adjusted, plus `bg*(1-mask)`).

**Batch driver — `generate_all_images.py`** (the real pipeline step): for every step-2 output folder in `INPUT_FOLDER`, for every image with a `mask_data/<img>.npy`:
1. Erodes the mask (`ERODE_KERNEL_SIZE=5`) to shrink it slightly off the hand's true edge.
2. Box-blurs the eroded mask (`BLUR_KERNEL_SIZE=5`) to soften the cutout edge.
3. Picks `NUM_IMAGES_TO_GENERATE=5` backgrounds at random, without replacement, from `BACKGROUND_IMAGES` (step 4's output pool).
4. For each: random gamma in `GAMMA_RANGE=[0.7, 1.3]`, composites, writes `OUTPUT_FOLDER/<video_folder>/<img_base>/<bg_name>_<gamma>.png`.

Uses `random.seed(27)` — reruns are reproducible as long as `BACKGROUND_IMAGES` glob order and count don't change.

Edit `INPUT_FOLDER`, `OUTPUT_FOLDER`, `BACKGROUND_IMAGES` at the top before running.

```bash
python generate_all_images.py
```

**Tuning helper — `generate_images.py`**: not part of the batch flow. Runs the erode/blur/gamma pipeline once on one hardcoded `IMAGE_PATH`/`MASK_PATH`/`BACKGOUND_IMG` and writes 4 comparison PNGs (`mask_orig_out.png`, `mask_eroded_out.png`, `mask_eroded_blurred_out.png`, `mask_eroded_blurred_gamma15_out.png`) to the current directory — use this to eyeball erosion/blur/gamma settings on one image before changing the constants used by `generate_all_images.py`.

## Recommended run order

1. (If not using DLC labels) `label_points_for_sam.py`
2. `extract_masks.py`
3. `trim_backgrounds.py` (independent, can happen any time before step 4)
4. `generate_all_images.py`
5. `delete_empty_mask_bg.py` — final cleanup pass over the composited output

## Other files in this folder

- `ff_test.py` — ad hoc scratch script for testing single-image mask extraction against a hardcoded FifthFinger image/label pair. Not part of the pipeline; imports a nonexistent top-level `utils.read_points`, so it will fail to run as-is without adjustment.
- `extract_masks.ipynb` — notebook version of step 2, useful for interactively inspecting masks (e.g. when `select_largest=False`) instead of shelling out to a saved PNG + terminal `input()`.
