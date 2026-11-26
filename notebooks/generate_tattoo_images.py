"""Add tattoo-augmented background composites (sibling of generate_all_images.py).

For every frame in labeled-data_mask/<video>/ this writes NUM_IMAGES_TO_GENERATE
images to new_bg/<video>/<img>/tattoo_<bg>_<gamma>.png, next to the background
composites from generate_all_images.py. Each one is:
  1. the original frame with 1..N random tattoos inked onto the hand,
  2. composited onto a random background exactly as generate_all_images.py does
     (same background pool, erode/blur of the SAM mask, random gamma).

Per tattoo, these are drawn at random (ranges below):
  - which tattoo design   (any file in TATTOO_FOLDER)
  - size                  (longest side of the full design, as a fraction of the
                           full mask size = longest side of its bounding box)
  - rotation              (degrees)
  - area                  (body area from DLC keypoints, see tattoo_utils.AREAS;
                           GROUP_PROBABILITIES: 80% arm, 15% hand, 5% finger)
  - crop                  (full: whole design inside the hand; half / quarter:
                           the design wraps round the finger/arm, placed across
                           the hand outline so ~1/2 or ~1/4 of it is on the skin)
  - ink strength          (how much the strong strokes darken the skin; every
                           design is rescaled to it, so none are too faint)
Every parameter is logged to new_bg/tattoo_params.csv, one row per tattoo.

DARK_INK_ONLY cuts out only the dark ink of each design (bright colours and
paper are dropped); set it False to keep every non-background pixel.

Backgrounds already used for a frame in new_bg/ are excluded, so the tattoo
images add new backgrounds. Frames whose SAM mask is under MIN_MASK_PIXELS are
skipped (SAM didn't find the hand). Tattoos never move the hand, so the source
frame's DLC labels stay valid.

Run from inside notebooks/, after generate_all_images.py.
"""

import csv
import glob
import os

import cv2
import numpy as np
import pandas as pd

import generate_image_utils
import tattoo_utils

TRI_PC = True
if TRI_PC:
    NDRIVE_PREFIX = r"/home/saboa/mnt/ndrive_andrea/BabakTaati"
else:
    NDRIVE_PREFIX = "N:\\BabakTaati"
    
JOINT = "thumb"  # "fifth_fingers" or "thumb"

if JOINT == "fifth_fingers":
    PROJECT = os.path.join(
        NDRIVE_PREFIX, "Estelle_EDS", "VALIDHAT-fifth_fingers-Estelle-2026-10-23"
    )
    BACKGROUND_IMAGES = os.path.join(
        NDRIVE_PREFIX, "Estelle_EDS", "backgrounds_fifth_finger_trimmed"
    )
elif JOINT == "thumb":
    PROJECT = os.path.join(
        NDRIVE_PREFIX, "Estelle_EDS", "VALIDHAT-thumb-Estelle-2026-10-23-second-run"
    )
    BACKGROUND_IMAGES = os.path.join(
        NDRIVE_PREFIX, "Andrea_EDS", "DLC", "backgrounds_thumb"
    )

TATTOO_FOLDER = os.path.join(NDRIVE_PREFIX, "Andrea_EDS", "DLC", "tattoos")
LABELED_DATA = os.path.join(PROJECT, "labeled-data")  # for keypoints (tattoo areas)
INPUT_FOLDER = os.path.join(PROJECT, "labeled-data_mask")
OUTPUT_FOLDER = os.path.join(PROJECT, "new_bg_tattoos")  # generate_all_images.py output
PARAMS_CSV = os.path.join(OUTPUT_FOLDER, "tattoo_params.csv")
# Tattoo images are named TATTOO_PREFIX + "<bg>_<gamma>.png" so they can be
# told apart from the background composites in the same folder.
TATTOO_PREFIX = "tattoo_"

IMG_EXT = "png"
NUM_IMAGES_TO_GENERATE = 2  # tattoo composites per frame

# Background compositing: same as generate_all_images.py
GAMMA_RANGE = [0.7, 1.3]
BLUR_KERNEL_SIZE = 4
ERODE_KERNEL_SIZE = 4

# Tattoo cut-out (see tattoo_utils.load_tattoo)
DARK_INK_ONLY = True  # keep only dark ink; False = everything that isn't background
DARK_INK_RANGE = (80, 160)  # brightness max(B,G,R): <= first fully ink, >= second dropped

# Tattoo randomisation
NUM_TATTOOS_RANGE = (1, 3)  # inclusive, per image
SIZE_RANGE = (0.1, 0.5)  # full-design longest side / full mask size (longest bbox side)
ROTATION_RANGE = (-180, 180)  # degrees
# Share of tattoos per body-area group (areas listed in tattoo_utils.AREAS).
# Within "arm", the forearm gets 3/4 and the wrist 1/4 (AREAS "weight").
GROUP_PROBABILITIES = {"arm": 0.80, "hand": 0.15, "finger": 0.05}
CROP_WEIGHTS ={"full": 1, "half": 1, "quarter": 1}  # relative odds
# Ink strength: share of skin brightness removed by a design's strong strokes
# (its 90th-percentile darkening). Each design is rescaled to a random value in
# this range, so faint/grey designs are boosted and none come out too dark.
# 0.5 = skin at half brightness under the ink, 0.85 = nearly black.
INK_STRENGTH_RANGE = (0.45, 0.75)
CENTER_JITTER = 0.05  # std of the random offset from the area's segment, x hand size
EDGE_BLUR_SIGMA = 0.7  # px, softens the tattoo outline
INNER_ERODE = 7  # px, full-tattoo centres stay this far inside the hand mask edge
NORMAL_SMOOTH_SIGMA = 5  # px, smoothing of the outline before taking its direction
# "full" tattoos must fit on the hand: try FULL_CANDIDATES spots in the area,
# keep the best; if under FULL_MIN_VISIBLE of the ink is on the hand, scale the
# design by FULL_SHRINK and retry, at most FULL_MAX_SHRINKS times
FULL_MIN_VISIBLE = 0.95
FULL_CANDIDATES = 12
FULL_SHRINK = 0.8
FULL_MAX_SHRINKS = 6
# Tattoos never overlap. Each one's footprint (convex hull of its ink) plus
# NO_OVERLAP_MARGIN px is reserved; later tattoos only use free skin. A wrapped
# tattoo tries WRAP_ATTEMPTS outline points and needs its visible share within
# WRAP_TOLERANCE of 1/2 or 1/4. A tattoo with no free spot is dropped.
NO_OVERLAP_MARGIN = 6
WRAP_ATTEMPTS = 10
WRAP_TOLERANCE = 0.1
MAX_RETRIES = 5  # redraw an image's tattoos if none could be placed

MIN_MASK_PIXELS = 100
SKIP_EXISTING = True  # skip frames that already have all their tattoo images
LIMIT_FOLDERS = 1  # e.g. 1 to try a single video folder first
SEED = 2026

TATTOO_CFG = dict(
    num_range=NUM_TATTOOS_RANGE, size_range=SIZE_RANGE,
    rotation_range=ROTATION_RANGE, crop_weights=CROP_WEIGHTS,
    ink_strength_range=INK_STRENGTH_RANGE, center_jitter=CENTER_JITTER,
    edge_blur_sigma=EDGE_BLUR_SIGMA, inner_erode=INNER_ERODE,
    normal_smooth_sigma=NORMAL_SMOOTH_SIGMA, full_min_visible=FULL_MIN_VISIBLE,
    full_candidates=FULL_CANDIDATES, full_shrink=FULL_SHRINK,
    full_max_shrinks=FULL_MAX_SHRINKS, group_probabilities=GROUP_PROBABILITIES,
    no_overlap_margin=NO_OVERLAP_MARGIN, wrap_attempts=WRAP_ATTEMPTS,
    wrap_tolerance=WRAP_TOLERANCE,
)
IMAGE_EXTS = (".jpg", ".jpeg", ".png")
PARAM_FIELDS = [
    "video", "image", "output", "background", "gamma", "tattoo_idx",
    "tattoo_file", "size_px", "size_frac", "rotation", "area", "crop",
    "visible_frac", "ink_strength", "ink_gain", "center_x", "center_y", "inked_pixels",
]


def list_images(folder):
    return sorted(
        f for f in glob.glob(os.path.join(folder, "*"))
        if os.path.splitext(f)[1].lower() in IMAGE_EXTS
    )


def load_tattoos():
    tattoos = []
    for path in list_images(TATTOO_FOLDER):
        bgr, alpha = tattoo_utils.load_tattoo(
            path, dark_ink_only=DARK_INK_ONLY, dark_range=DARK_INK_RANGE
        )
        name = os.path.basename(path)
        if (alpha > 0.5).sum() < 50:
            print(f"  skip tattoo {name}: (almost) no ink found")
            continue
        coverage = float((alpha > 0.5).mean())
        if coverage > 0.6:
            print(f"  WARNING {name}: {coverage:.0%} of the trimmed image counts as ink;"
                  " it may be a photo rather than a design on a plain background")
        tattoos.append((name, bgr, alpha))
    return tattoos


def read_labels(video):
    """{image name: label row} from labeled-data/<video>/CollectedData_*, or {}."""
    video_dir = os.path.join(LABELED_DATA, video)
    h5 = glob.glob(os.path.join(video_dir, "CollectedData_*.h5"))
    csvs = glob.glob(os.path.join(video_dir, "CollectedData_*.csv"))
    if h5:
        df = pd.read_hdf(h5[0])
    elif csvs:
        df = pd.read_csv(csvs[0], header=[0, 1, 2], index_col=[0, 1, 2])
    else:
        return {}
    return {key[-1]: row for key, row in df.iterrows()}


def used_backgrounds(video, image_base):
    """Background file stems already composited for this frame in new_bg/."""
    names = glob.glob(os.path.join(OUTPUT_FOLDER, video, image_base, f"*.{IMG_EXT}"))
    stems = [os.path.splitext(os.path.basename(n))[0] for n in names]
    # "[tattoo_]<bg stem>_<gamma>.png" -> "<bg stem>"
    return {
        (s[len(TATTOO_PREFIX):] if s.startswith(TATTOO_PREFIX) else s).rsplit("_", 1)[0]
        for s in stems
    }


def soft_mask(raw_mask):
    """Erode + box-blur, exactly as generate_all_images.py."""
    erode_kernel = np.ones((ERODE_KERNEL_SIZE, ERODE_KERNEL_SIZE), np.uint8)
    mask = cv2.erode(raw_mask, erode_kernel, iterations=1)
    blur_kernel = np.ones((BLUR_KERNEL_SIZE, BLUR_KERNEL_SIZE), np.float32) / (
        BLUR_KERNEL_SIZE**2
    )
    return cv2.filter2D(mask, -1, blur_kernel)


def process_frame(video, image_path, labels, backgrounds, tattoos, rng, log, stats):
    image_name = os.path.basename(image_path)
    image_base = os.path.splitext(image_name)[0]
    out_dir = os.path.join(OUTPUT_FOLDER, video, image_base)
    existing = glob.glob(os.path.join(out_dir, f"{TATTOO_PREFIX}*.{IMG_EXT}"))
    # With SKIP_EXISTING, only top up to NUM_IMAGES_TO_GENERATE (a run that
    # stopped mid-frame left fewer); without it, always add a full set.
    to_make = NUM_IMAGES_TO_GENERATE - len(existing) if SKIP_EXISTING else NUM_IMAGES_TO_GENERATE
    if to_make <= 0:
        stats["existing"] += 1
        return

    mask_path = os.path.join(INPUT_FOLDER, video, "mask_data", f"{image_base}.npy")
    if not os.path.exists(mask_path):
        stats["no_mask"] += 1
        return
    raw_mask = np.load(mask_path).squeeze().astype(np.float32)
    if raw_mask.sum() < MIN_MASK_PIXELS:
        stats["empty_mask"] += 1
        return
    image = generate_image_utils.imread(image_path)
    if image.shape[:2] != raw_mask.shape:
        print(f"  skip {video}/{image_name}: image {image.shape[:2]} != mask {raw_mask.shape}")
        stats["size_mismatch"] += 1
        return
    mask = soft_mask(raw_mask)

    keypoints = tattoo_utils.keypoints_from_row(labels.get(image_name))
    if not keypoints:
        stats["no_keypoints"] += 1  # still fine: areas fall back to "anywhere"

    used = used_backgrounds(video, image_base)
    pool = [b for b in backgrounds if os.path.splitext(os.path.basename(b))[0] not in used]
    if len(pool) < to_make:
        pool = backgrounds
    chosen = rng.choice(len(pool), to_make, replace=False)

    os.makedirs(out_dir, exist_ok=True)
    for bg_i in chosen:
        bg_path = pool[bg_i]
        bg = generate_image_utils.imread(bg_path)
        bg = cv2.resize(bg, (image.shape[1], image.shape[0]))
        bg_base = os.path.splitext(os.path.basename(bg_path))[0]

        for _ in range(MAX_RETRIES):
            tattooed, params, dropped = tattoo_utils.add_tattoos(
                image, raw_mask, keypoints, tattoos, JOINT, TATTOO_CFG, rng
            )
            stats["dropped"] += dropped
            if params:
                break
        if not params:
            stats["no_tattoo"] += 1
        gamma = rng.uniform(*GAMMA_RANGE)
        combined = generate_image_utils.apply_mask(tattooed, bg, mask, gamma)
        combined = np.clip(combined, 0, 255).astype(np.uint8)
        out_name = f"{TATTOO_PREFIX}{bg_base}_{gamma:03f}.{IMG_EXT}"
        generate_image_utils.imwrite(os.path.join(out_dir, out_name), combined)

        for p in params:
            log.writerow(dict(video=video, image=image_name, output=out_name,
                              background=os.path.basename(bg_path),
                              gamma=round(gamma, 4), **p))
        stats["images"] += 1
        stats["tattoos"] += len(params)
        stats["tattoo_pixels_zero"] += sum(p["inked_pixels"] == 0 for p in params)


def main():
    rng = np.random.default_rng(SEED)
    backgrounds = list_images(BACKGROUND_IMAGES)
    tattoos = load_tattoos()
    folders = sorted(d for d in glob.glob(os.path.join(INPUT_FOLDER, "*")) if os.path.isdir(d))
    if LIMIT_FOLDERS:
        folders = folders[:LIMIT_FOLDERS]

    print(f"{JOINT}: {len(folders)} video folders, {len(backgrounds)} backgrounds,"
          f" {len(tattoos)} tattoos")
    print(f"  writing to {OUTPUT_FOLDER}")
    if not backgrounds or not tattoos:
        raise SystemExit("No backgrounds or no tattoos found, check the paths above.")

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    new_log = not os.path.exists(PARAMS_CSV)
    stats = dict.fromkeys(
        ["images", "tattoos", "tattoo_pixels_zero", "dropped", "no_tattoo", "existing", "no_mask",
         "empty_mask", "size_mismatch", "no_keypoints"], 0,
    )
    with open(PARAMS_CSV, "a", newline="", encoding="utf-8") as f:
        log = csv.DictWriter(f, fieldnames=PARAM_FIELDS)
        if new_log:
            log.writeheader()
        for folder_i, folder in enumerate(folders):
            video = os.path.basename(folder)
            labels = read_labels(video)
            images = sorted(glob.glob(os.path.join(folder, f"*.{IMG_EXT}")))
            print(f"[{folder_i + 1}/{len(folders)}] {video}: {len(images)} frames")
            for image_path in images:
                process_frame(video, image_path, labels, backgrounds, tattoos, rng, log, stats)
            f.flush()

    print("\nDone.")
    print(f"  tattoo images written:              {stats['images']}")
    print(f"  tattoos placed:                     {stats['tattoos']}"
          f" ({stats['tattoo_pixels_zero']} landed off the hand entirely)")
    print(f"  tattoos dropped, no free spot:      {stats['dropped']}")
    print(f"  images left without any tattoo:     {stats['no_tattoo']}")
    print(f"  frames skipped, already done:       {stats['existing']}")
    print(f"  frames skipped, no mask file:       {stats['no_mask']}")
    print(f"  frames skipped, mask < {MIN_MASK_PIXELS} px:      {stats['empty_mask']}")
    print(f"  frames skipped, image/mask size:    {stats['size_mismatch']}")
    print(f"  frames without keypoints (anywhere):{stats['no_keypoints']}")
    print(f"  parameters logged to {PARAMS_CSV}")


if __name__ == "__main__":
    main()
