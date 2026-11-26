import os, glob
import random
import numpy as np
import cv2

from icecream import ic
import generate_image_utils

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
    # Output of trim_backgrounds.py
    BACKGROUND_IMAGES = os.path.join(
        NDRIVE_PREFIX, "Estelle_EDS", "backgrounds_fifth_finger_trimmed"
    )
elif JOINT == "thumb":
    PROJECT = os.path.join(
        NDRIVE_PREFIX, "Estelle_EDS", "VALIDHAT-thumb-Estelle-2026-10-23-second-run"
    )
    # Already 1920x1080, no trimming needed
    BACKGROUND_IMAGES = os.path.join(
        NDRIVE_PREFIX, "Andrea_EDS", "DLC", "backgrounds_thumb"
    )

INPUT_FOLDER = os.path.join(PROJECT, "labeled-data_mask")
OUTPUT_FOLDER = os.path.join(PROJECT, "new_bg_v2")


IMG_EXT = "png"
NUM_IMAGES_TO_GENERATE = 5
GAMMA_RANGE = [0.7, 1.3]

BLUR_KERNEL_SIZE = 4
ERODE_KERNEL_SIZE = 4

random.seed(27)

# Only image files: the folders also hold a Windows Thumbs.db cache
background_images = [
    f
    for f in glob.glob(os.path.join(BACKGROUND_IMAGES, "*"))
    if os.path.splitext(f)[1].lower() in (".jpg", ".jpeg", ".png")
]
ic(len(background_images))


def add_new_background(image, mask, background_name, output_folder):
    bg = generate_image_utils.imread(background_name)
    bg = cv2.resize(bg, (image.shape[1], image.shape[0]))

    bg_image_base = os.path.splitext(os.path.split(background_name)[-1])[0]
    gamma = random.uniform(*GAMMA_RANGE)
    combined_image = generate_image_utils.apply_mask(image, bg, mask, gamma)
    output_image_name = os.path.join(
        output_folder, f"{bg_image_base}_{gamma:03f}.{IMG_EXT}"
    )
    generate_image_utils.imwrite(output_image_name, combined_image)


if __name__ == "__main__":
    all_folders = glob.glob(os.path.join(INPUT_FOLDER, "*"))

    ic(len(all_folders))
    for folder_i, folder in enumerate(all_folders):
        ic(folder_i, folder)
        images = glob.glob(os.path.join(folder, f"*.{IMG_EXT}"))
        video_folder = os.path.split(folder)[-1]
        for image_path in images:
            image_name = os.path.split(image_path)[-1]
            image_name_base = os.path.splitext(image_name)[0]

            output_folder_cur = os.path.join(
                OUTPUT_FOLDER, video_folder, image_name_base
            )
            os.makedirs(output_folder_cur, exist_ok=True)

            mask_path = os.path.join(folder, "mask_data", f"{image_name_base}.npy")
            # quit()
            # The original image and mask don't change for each image, load once only
            raw_image = generate_image_utils.imread(image_path)
            raw_mask = np.load(mask_path).squeeze()

            erode_kernel = np.ones((ERODE_KERNEL_SIZE, ERODE_KERNEL_SIZE), np.uint8)
            mask_eroded = cv2.erode(raw_mask, erode_kernel, iterations=1)

            blur_kernel = np.ones((BLUR_KERNEL_SIZE, BLUR_KERNEL_SIZE), np.float32) / (
                BLUR_KERNEL_SIZE**2
            )
            mask_eroded_blurred = cv2.filter2D(mask_eroded, -1, blur_kernel)

            # Use random.sample for selection without replacement
            random_backgrounds = random.sample(
                background_images, NUM_IMAGES_TO_GENERATE
            )
            for bg in random_backgrounds:
                add_new_background(
                    raw_image, mask_eroded_blurred, bg, output_folder_cur
                )
