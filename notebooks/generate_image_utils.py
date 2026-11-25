import os

import numpy as np
import cv2


# cv2.imread/imwrite can't open non-ASCII paths on Windows (e.g. "图片_....jpg"):
# imread returns None and imwrite silently writes nothing. These go through
# numpy file I/O instead, which handles any filename.
def imread(path, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)


def imwrite(path, image):
    ok, buf = cv2.imencode(os.path.splitext(path)[1], image)
    if not ok:
        raise IOError(f"Could not encode image for {path}")
    buf.tofile(path)


def adjust_gamma(image, gamma=1.0):
    image = image.astype(np.uint8)
    invGamma = 1.0 / gamma
    table = np.array(
        [((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]
    ).astype("uint8")

    return cv2.LUT(image, table)


def apply_mask(image, bg, mask, fg_gamma=1):
    mask = np.expand_dims(mask, axis=2)

    hand = image * mask
    hand = adjust_gamma(hand, fg_gamma)

    return hand + bg * (1 - mask)
