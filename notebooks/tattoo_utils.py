"""Tattoo logic for generate_tattoo_images.py.

A tattoo source image is a design on a plain light background (no alpha
channel). load_tattoo() turns it into (ink colour, alpha), where alpha is how
far each pixel is from the background colour estimated from the image border.
The ink is multiplied into the skin (out = skin * ink), so the hand's own
shading and lighting show through, like real ink. Every tattoo is clipped to
the hand mask, so nothing lands on the background.

"full" tattoos are centred inside the hand. "half"/"quarter" tattoos wrap round
the finger or arm: the whole design is placed across the hand's outline so that
only ~1/2 or ~1/4 of its ink is on the skin, and the mask hides the rest.
"""

import cv2
import numpy as np

import generate_image_utils

# Body areas a tattoo can be centred on. Each is a line through two points,
# a and b, each a DLC keypoint or a tuple of keypoints (their midpoint). The
# centre is a + t * (b - a) with t uniform in the range `t`, plus a little
# jitter, then snapped onto the hand mask. t outside [0, 1] extends the line
# past a or b; the fifth-finger forearm, for instance, has no keypoint, so it
# runs from the wrist away from the knuckles (t < 0).
#
# Each area belongs to a group ("arm", "hand", "finger"). A tattoo first picks
# a group with the probabilities given to add_tattoos (GROUP_PROBABILITIES in
# generate_tattoo_images.py), then an area in that group in proportion to
# `weight`. Groups whose keypoints aren't labeled in a frame are dropped and
# the rest renormalised; with none left, the tattoo goes "anywhere" on the mask.
_WRIST_MID = ("Wrist", "Wrist_Inner")
_PINKY_RING_MCP = ("Pinky_MCP", "RingFinger_MCP")
AREAS = {
    "fifth_fingers": {
        "forearm": dict(a="Wrist", b=_PINKY_RING_MCP, t=(-1.8, -0.2), group="arm", weight=3),
        "wrist": dict(a="Wrist", b="Wrist", t=(0, 0), group="arm", weight=1),
        "hand_body": dict(a="Wrist", b=_PINKY_RING_MCP, t=(0.2, 1), group="hand"),
        "knuckles": dict(a="Pinky_MCP", b="RingFinger_MCP", t=(0, 1), group="hand"),
        "pinky_proximal": dict(a="Pinky_MCP", b="Pinky_PIP", t=(0, 1), group="finger"),
        "pinky_distal": dict(a="Pinky_PIP", b="Pinky_TIP", t=(0, 1), group="finger"),
        "ring_finger": dict(a="RingFinger_MCP", b="RingFinger_TIP", t=(0, 1), group="finger"),
    },
    "thumb": {
        "forearm": dict(a=_WRIST_MID, b="Forearm", t=(0.2, 1.3), group="arm", weight=3),
        "wrist": dict(a="Wrist_Inner", b="Wrist", t=(0, 1), group="arm", weight=1),
        "hand_thumb_side": dict(a=_WRIST_MID, b="Thumb_MCP", t=(0.2, 1), group="hand"),
        "hand_index_side": dict(a=_WRIST_MID, b="IndexFinger_MCP", t=(0.2, 1), group="hand"),
        "thumb_web": dict(a="Thumb_MCP", b="IndexFinger_MCP", t=(0, 1), group="hand"),
        "thumb": dict(a="Thumb_MCP", b="Thumb_TIP", t=(0, 1), group="finger"),
        "index_finger": dict(a="IndexFinger_MCP", b="IndexFinger_TIP", t=(0, 1), group="finger"),
    },
}

# Share of the design's ink left visible on the hand. "half"/"quarter" tattoos
# wrap round the finger/arm: the rest of the design is past the hand's outline,
# on the far side, so the visible part is cut by the skin silhouette.
CROP_FRACTION = {"full": 1.0, "half": 0.5, "quarter": 0.25}


# ---------------------------------------------------------------- tattoo source


def load_tattoo(path, dark_ink_only=False, dark_range=(80, 160),
                bg_tolerance=25, full_ink_at=100, min_alpha=0.05):
    """Return (bgr uint8, alpha float32 in [0,1]) trimmed to the design's bbox.

    dark_ink_only=False: any pixel that differs from the border (background)
      colour is ink. Pixels within bg_tolerance (max channel difference) of it
      are transparent; pixels full_ink_at or more away are fully opaque.
    dark_ink_only=True: only dark pixels are ink, judged by brightness
      V = max(B, G, R), so bright colours (red, yellow, light shading) and
      light/grey paper are dropped while black and dark-coloured ink is kept.
      V <= dark_range[0] is fully opaque, V >= dark_range[1] is transparent,
      linear in between (keeps anti-aliased edges smooth).
    """
    img = generate_image_utils.imread(path)
    if img is None:
        raise IOError(f"Could not read tattoo {path}")
    if dark_ink_only:
        value = img.max(axis=2).astype(np.float32)
        dark, light = dark_range
        alpha = np.clip((light - value) / (light - dark), 0, 1)
    else:
        border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]).astype(np.float32)
        bg_colour = np.median(border, axis=0)
        dist = np.abs(img.astype(np.float32) - bg_colour).max(axis=2)
        alpha = np.clip((dist - bg_tolerance) / (full_ink_at - bg_tolerance), 0, 1)
    alpha = alpha.astype(np.float32)
    return trim(img, alpha, min_alpha)


def trim(bgr, alpha, min_alpha=0.05):
    ys, xs = np.nonzero(alpha > min_alpha)
    if len(ys) == 0:
        return bgr, alpha
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return bgr[y0:y1, x0:x1], alpha[y0:y1, x0:x1]


# ------------------------------------------------------------ random transforms


def scale(bgr, alpha, factor):
    h, w = alpha.shape
    size = (max(1, round(w * factor)), max(1, round(h * factor)))
    interp = cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR
    return cv2.resize(bgr, size, interpolation=interp), cv2.resize(alpha, size, interpolation=interp)


def rotate(bgr, alpha, angle):
    """Rotate by angle degrees (counter-clockwise), growing the canvas to fit."""
    h, w = alpha.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    new_w, new_h = int(np.ceil(h * sin + w * cos)), int(np.ceil(h * cos + w * sin))
    m[0, 2] += new_w / 2 - w / 2
    m[1, 2] += new_h / 2 - h / 2
    bgr = cv2.warpAffine(bgr, m, (new_w, new_h), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    alpha = cv2.warpAffine(alpha, m, (new_w, new_h), flags=cv2.INTER_LINEAR, borderValue=0)
    return bgr, alpha


# ---------------------------------------------------------------- placement


def keypoints_from_row(row):
    """DLC label row (index: scorer, bodypart, coord) -> {bodypart: (x, y)}, NaNs dropped."""
    pts = {}
    if row is None:
        return pts
    for bp in row.index.get_level_values(1).unique():
        x = row.xs((bp, "x"), level=(1, 2)).iloc[0]
        y = row.xs((bp, "y"), level=(1, 2)).iloc[0]
        if np.isfinite(x) and np.isfinite(y):
            pts[bp] = (float(x), float(y))
    return pts


def resolve_point(spec, keypoints):
    """A keypoint name, or a tuple of names (-> midpoint). None if any is unlabeled."""
    names = (spec,) if isinstance(spec, str) else spec
    if not all(n in keypoints for n in names):
        return None
    return np.mean([keypoints[n] for n in names], axis=0)


def available_areas(joint, keypoints):
    """{group: [area names]} for the areas whose keypoints are labeled in this frame."""
    groups = {}
    for name, area in AREAS[joint].items():
        if resolve_point(area["a"], keypoints) is not None and \
                resolve_point(area["b"], keypoints) is not None:
            groups.setdefault(area["group"], []).append(name)
    return groups


def pick_area(joint, groups, group_probabilities, rng):
    """Group by group_probabilities (renormalised over available groups), then an area by weight."""
    names = [g for g in group_probabilities if g in groups and group_probabilities[g] > 0]
    if not names:
        return "anywhere"
    p = np.array([group_probabilities[g] for g in names], float)
    group = names[rng.choice(len(names), p=p / p.sum())]
    areas = groups[group]
    w = np.array([AREAS[joint][a].get("weight", 1) for a in areas], float)
    return str(areas[rng.choice(len(areas), p=w / w.sum())])


def area_point(area, joint, keypoints, candidates_yx, hand_scale, jitter, rng):
    """Random (x, y) for the given area, snapped to the nearest candidate pixel.

    candidates_yx: the pixels the point may land on (hand interior for full
    tattoos, hand outline for wrapped ones). "anywhere" picks one at random.
    """
    if area == "anywhere":
        y, x = candidates_yx[rng.integers(len(candidates_yx))]
        return float(x), float(y)
    spec = AREAS[joint][area]
    a, b = resolve_point(spec["a"], keypoints), resolve_point(spec["b"], keypoints)
    p = a + rng.uniform(*spec["t"]) * (b - a) + rng.normal(0, jitter * hand_scale, 2)
    d2 = (candidates_yx[:, 1] - p[0]) ** 2 + (candidates_yx[:, 0] - p[1]) ** 2
    y, x = candidates_yx[np.argmin(d2)]
    return float(x), float(y)


def _window(shape, size, center):
    """Overlap of a tattoo of size (h, w) centred at center with a frame of shape (H, W).

    Returns (tattoo slices, frame slices), or None if they don't overlap.
    """
    th, tw = size
    H, W = shape
    x0, y0 = int(round(center[0] - tw / 2)), int(round(center[1] - th / 2))
    fx0, fy0, fx1, fy1 = max(x0, 0), max(y0, 0), min(x0 + tw, W), min(y0 + th, H)
    if fx0 >= fx1 or fy0 >= fy1:
        return None
    return (
        (slice(fy0 - y0, fy1 - y0), slice(fx0 - x0, fx1 - x0)),
        (slice(fy0, fy1), slice(fx0, fx1)),
    )


def visible_fraction(alpha, mask_u8, center):
    """Share of the tattoo's ink that lands on the hand when centred at center."""
    total = alpha.sum()
    win = _window(mask_u8.shape, alpha.shape, center)
    if win is None or total <= 0:
        return 0.0
    t, f = win
    return float((alpha[t] * mask_u8[f]).sum() / total)


def footprint(alpha, margin):
    """(hull, hull dilated by margin px) of the design's ink, as uint8 0/1 masks.

    The convex hull counts the gaps inside a design as taken, so no other
    tattoo can sit inside one. The dilated copy is what gets marked as occupied,
    which keeps a margin between neighbouring tattoos.
    """
    hull = np.zeros(alpha.shape, np.uint8)
    pts = cv2.findNonZero((alpha > 0.05).astype(np.uint8))
    if pts is not None:
        cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
    if margin <= 0:
        return hull, hull
    pad = int(margin)
    big = cv2.copyMakeBorder(hull, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
    return hull, cv2.dilate(big, k)


def overlaps(hull, mask_u8, occupied, center):
    """True if the visible part of the tattoo (hull on the skin) touches occupied skin."""
    win = _window(mask_u8.shape, hull.shape, center)
    if win is None:
        return False
    t, f = win
    return bool((hull[t] & mask_u8[f] & occupied[f]).any())


def mark_occupied(hull_dilated, mask_u8, occupied, center):
    win = _window(mask_u8.shape, hull_dilated.shape, center)
    if win is not None:
        t, f = win
        occupied[f] |= hull_dilated[t] & mask_u8[f]


def wrap_center(alpha, hull, mask_u8, occupied, anchor, normal, target, steps=61):
    """Centre that puts ~target of the ink on the hand, straddling its outline.

    Slides the tattoo along the outline's outward normal through anchor (an
    outline pixel) and keeps the position whose visible ink share is closest to
    target, among positions that don't overlap another tattoo. The rest falls
    off the hand, i.e. "round the other side", so the cut follows the skin's
    silhouette rather than a straight line. Returns (centre, error) or
    (None, inf) if every position overlaps.
    """
    reach = max(alpha.shape)
    best, best_err = None, np.inf
    for d in np.linspace(-reach, reach, steps):
        c = (anchor[0] + d * normal[0], anchor[1] + d * normal[1])
        err = abs(visible_fraction(alpha, mask_u8, c) - target)
        if err < best_err and not overlaps(hull, mask_u8, occupied, c):
            best, best_err = c, err
    return best, best_err


def darkness(bgr, alpha):
    """Per-pixel, per-channel share of skin brightness the ink removes (0 = none, 1 = black)."""
    return alpha[..., None] * (1 - bgr.astype(np.float32) / 255.0)


def paste(image, hand_mask, bgr, alpha, center, strength, edge_blur_sigma,
          max_gain=10.0, max_darkness=0.9):
    """Multiply-blend the tattoo into image (float32, modified in place), clipped to hand_mask.

    The ink is rescaled so that its strong strokes (the 90th percentile of the
    design's darkening, over its ink pixels) remove `strength` of the skin's
    brightness, whatever the source design: faint/grey designs are boosted (at
    most max_gain times), very black ones toned down. Relative shading and
    colour within the design are kept.
    Returns (inked pixel count, gain applied).
    """
    if edge_blur_sigma > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), edge_blur_sigma)
    dark = darkness(bgr, alpha)
    strong = dark.max(axis=2)[alpha > 0.05]
    ref = float(np.percentile(strong, 90)) if strong.size else 0.0
    gain = min(strength / ref, max_gain) if ref > 1e-3 else 1.0
    win = _window(hand_mask.shape, alpha.shape, center)
    if win is None:
        return 0, gain
    t, f = win
    d = np.clip(dark[t] * gain, 0, max_darkness) * hand_mask[f][..., None]
    image[f] *= 1 - d
    return int((d.max(axis=2) > 0.1).sum()), gain


def add_tattoos(image, hand_mask, keypoints, tattoos, joint, cfg, rng):
    """Add a random number of tattoos to a copy of image.

    image: uint8 BGR frame. hand_mask: float 0/1, same HxW.
    tattoos: list of (name, bgr, alpha) from load_tattoo().
    cfg: dict with the range constants from generate_tattoo_images.py.
    Tattoos never overlap: a tattoo with no free spot is dropped.
    Returns (uint8 image, list of per-tattoo parameter dicts, number dropped).
    """
    out = image.astype(np.float32)
    mask_u8 = (hand_mask > 0.5).astype(np.uint8)
    hand_scale = float(np.sqrt(mask_u8.sum()))  # for position jitter
    # Tattoo size reference: the full mask's extent (longest bounding-box side)
    ys, xs = np.nonzero(mask_u8)
    mask_extent = float(max(ys.max() - ys.min(), xs.max() - xs.min()) + 1)
    inner = cv2.erode(mask_u8, np.ones((cfg["inner_erode"],) * 2, np.uint8))
    inner_yx = np.argwhere(inner if inner.any() else mask_u8)

    # Hand outline, for wrapped (half/quarter) tattoos. Pixels on the frame
    # border are left out: there the hand leaves the picture, it doesn't end.
    outline = mask_u8 - cv2.erode(mask_u8, np.ones((3, 3), np.uint8))
    outline[:3, :] = outline[-3:, :] = outline[:, :3] = outline[:, -3:] = 0
    outline_yx = np.argwhere(outline)
    # Outward normal = minus the gradient of a smoothed mask
    smooth = cv2.GaussianBlur(mask_u8.astype(np.float32), (0, 0), cfg["normal_smooth_sigma"])
    grad_y, grad_x = np.gradient(smooth)

    area_groups = available_areas(joint, keypoints)
    crops, crop_w = zip(*cfg["crop_weights"].items())
    crop_p = np.array(crop_w, float) / sum(crop_w)

    occupied = np.zeros_like(mask_u8)  # skin already taken by a tattoo (+ margin)
    margin = cfg["no_overlap_margin"]
    params, dropped = [], 0
    n = int(rng.integers(cfg["num_range"][0], cfg["num_range"][1] + 1))
    for i in range(n):
        name, bgr, alpha = tattoos[rng.integers(len(tattoos))]
        size_frac = rng.uniform(*cfg["size_range"])
        target = max(4.0, size_frac * mask_extent)  # longest side of the FULL design
        factor = target / max(alpha.shape)
        crop = str(rng.choice(crops, p=crop_p))
        angle = rng.uniform(*cfg["rotation_range"])
        area = pick_area(joint, area_groups, cfg["group_probabilities"], rng)
        strength = rng.uniform(*cfg["ink_strength_range"])

        t_bgr, t_alpha = scale(bgr, alpha, factor)
        t_bgr, t_alpha = rotate(t_bgr, t_alpha, angle)
        hull, hull_dilated = footprint(t_alpha, margin)
        jitter = cfg["center_jitter"]
        center = None
        if crop == "full" or len(outline_yx) == 0:
            # whole design inside the hand: try a few free spots in the area,
            # keep the one showing the most ink; if it still hangs off the hand
            # (big design on a thin arm) or every spot overlaps another tattoo,
            # shrink it and try again
            for _ in range(cfg["full_max_shrinks"] + 1):
                spots = [
                    area_point(area, joint, keypoints, inner_yx, hand_scale, jitter, rng)
                    for _ in range(cfg["full_candidates"])
                ]
                free = [c for c in spots if not overlaps(hull, mask_u8, occupied, c)]
                if free:
                    vis = [visible_fraction(t_alpha, mask_u8, c) for c in free]
                    center = free[int(np.argmax(vis))]
                    if max(vis) >= cfg["full_min_visible"]:
                        break
                if max(t_alpha.shape) < 8:
                    break
                t_bgr, t_alpha = scale(t_bgr, t_alpha, cfg["full_shrink"])
                hull, hull_dilated = footprint(t_alpha, margin)
                target *= cfg["full_shrink"]
                if center is not None:
                    # keep the free spot found so far unless a smaller size does better
                    if overlaps(hull, mask_u8, occupied, center):
                        center = None
        else:
            # wraps round the skin: straddle the outline near this area; try
            # other outline points if every position here overlaps a tattoo
            best_err = np.inf
            for _ in range(cfg["wrap_attempts"]):
                anchor = area_point(area, joint, keypoints, outline_yx, hand_scale, jitter, rng)
                ax, ay = int(anchor[0]), int(anchor[1])
                normal = np.array([-grad_x[ay, ax], -grad_y[ay, ax]])
                norm = np.linalg.norm(normal)
                if norm < 1e-6:
                    theta = rng.uniform(0, 2 * np.pi)
                    normal = np.array([np.cos(theta), np.sin(theta)])
                else:
                    normal /= norm
                c, err = wrap_center(t_alpha, hull, mask_u8, occupied, anchor, normal,
                                     CROP_FRACTION[crop])
                if c is not None and err < best_err:
                    center, best_err = c, err
                if best_err <= cfg["wrap_tolerance"]:
                    break
            if best_err > cfg["wrap_tolerance"]:
                center = None
        if center is None:
            dropped += 1
            continue

        visible = visible_fraction(t_alpha, mask_u8, center)
        inked, gain = paste(out, hand_mask, t_bgr, t_alpha, center, strength,
                            cfg["edge_blur_sigma"])
        mark_occupied(hull_dilated, mask_u8, occupied, center)

        params.append(dict(
            tattoo_idx=len(params), tattoo_file=name, size_px=round(target, 1),
            size_frac=round(size_frac, 3), rotation=round(angle, 1), area=area,
            crop=crop, visible_frac=round(visible, 3),
            ink_strength=round(strength, 3), ink_gain=round(gain, 2),
            center_x=round(center[0], 1), center_y=round(center[1], 1),
            inked_pixels=inked,
        ))
    return np.clip(out, 0, 255).astype(np.uint8), params, dropped
