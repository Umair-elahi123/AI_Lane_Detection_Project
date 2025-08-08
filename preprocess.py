import cv2
import numpy as np

CLASS_COLORS = {
    0: (255, 0, 0),    # Dotted Lane -> Blue
    1: (0, 0, 255),    # Full Lane   -> Red
}

def remove_small_objects(mask, min_area=400):
    """Remove small connected components from binary mask."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask)
    for i in range(1, num_labels):  # skip background
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == i] = 255
    return cleaned

def preprocess_frame(results):
    masks = results.masks
    classes = results.boxes.cls if results.boxes else None

    if masks is None or masks.data is None:
        return results.orig_img

    mask_tensor = masks.data
    mask_numpy = mask_tensor.cpu().numpy()
    orig_img = results.orig_img.copy()
    orig_h, orig_w = orig_img.shape[:2]
    overlay = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)

    for i, mask in enumerate(mask_numpy):
        class_id = int(classes[i]) if classes is not None else 0
        color = CLASS_COLORS.get(class_id, (0, 255, 0))

        # Resize and binarize mask
        resized_mask = cv2.resize(mask, (orig_w, orig_h))
        binary_mask = (resized_mask > 0.5).astype(np.uint8) * 255

        # Morphological filtering: open + close to remove noise and smooth
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=2)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)

        # Remove small objects
        final_mask = remove_small_objects(cleaned, min_area=800)

        # Optional dilation to reduce thickness (use small kernel)
        thin_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        final_mask = cv2.erode(final_mask, thin_kernel, iterations=1)

        # Smooth edges using Gaussian blur
        blurred = cv2.GaussianBlur(final_mask, (9, 9), 1)

        # Colorize mask
        color_mask = np.zeros_like(overlay)
        for c in range(3):
            color_mask[:, :, c] = blurred * (color[c] / 255)

        overlay = cv2.add(overlay, color_mask)

    # Apply glow/smooth blending
    overlay = cv2.GaussianBlur(overlay, (7, 7), 1.5)
    result = cv2.addWeighted(orig_img, 0.75, overlay, 0.5, 0)

    return result
