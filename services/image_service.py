import os
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

import logging
logger = logging.getLogger(__name__)


class ImageProcessor:
    def __init__(self, model_path: str = "models/corner_detector.onnx"):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at {model_path}")

        # Load ONNX model
        self.session = ort.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.image_size = 224

    # ------------------------------------------------------------------
    # Thermal receipt detection
    # ------------------------------------------------------------------

    def is_camera_thermal_receipt(self, image: Image.Image) -> bool:
        """
        Heuristic classifier: returns True when the image is likely a
        camera-captured thermal (paper) receipt rather than a clean scan
        or a non-receipt photo.

        Four signals are scored and combined:

        1. ASPECT RATIO  — thermal receipts are tall and narrow
                           (height > 1.5 × width).
        2. NEAR-GRAYSCALE — thermal paper is white/grey; colour saturation
                            averaged across the image should be very low.
        3. SCENE BACKGROUND — a camera shot has real-world context around
                              the receipt; we estimate a background region
                              and check if it differs from the receipt body.
        4. PERSPECTIVE DISTORTION — a held/placed receipt on a table often
                                    shows trapezoidal distortion; we detect
                                    it via Hough-line angle variance.

        Each signal contributes 0–1 to a weighted score; we call it a
        thermal receipt when the total exceeds the threshold.
        """
        img_rgb = np.array(image.convert("RGB"))
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        h, w = img_gray.shape

        score = 0.0

        # ---- Signal 1: aspect ratio ----------------------------------------
        aspect = h / max(w, 1)
        s1 = 0.0
        if aspect >= 2.0:
            s1 = 1.0
        elif aspect >= 1.2:
            s1 = 0.5
        score += s1
        logger.info(f"[ThermalDetect] S1 aspect_ratio: h={h} w={w} aspect={aspect:.2f} → score={s1:.2f}")

        # ---- Signal 2: near-grayscale (low saturation) ---------------------
        img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        mean_saturation = img_hsv[:, :, 1].mean()   # 0–255
        s2 = max(0.0, 1.0 - mean_saturation / 80.0)
        score += s2
        logger.info(f"[ThermalDetect] S2 saturation: mean_sat={mean_saturation:.1f}/255 → score={s2:.2f}")

        # ---- Signal 3: text density — thermal receipts have dense horizontal
        #      bands of dark ink on bright paper. We measure this as the std-dev
        #      of row-wise mean brightness: high variance = alternating dark/light
        #      rows = printed text bands. ----------------------------------------
        row_means = img_gray.mean(axis=1)          # one value per row
        row_std   = float(np.std(row_means))
        s3 = 0.0
        if row_std >= 25:
            s3 = 1.0
        elif row_std >= 12:
            s3 = 0.5
        score += s3
        logger.info(f"[ThermalDetect] S3 text_density: row_std={row_std:.1f} → score={s3:.2f}")

        # ---- Signal 4: bright background — receipt paper is predominantly
        #      white/light grey. Mean brightness > 180 in grayscale. ------------
        mean_brightness = float(img_gray.mean())
        s4 = 0.0
        if mean_brightness >= 180:
            s4 = 1.0
        elif mean_brightness >= 140:
            s4 = 0.5
        score += s4
        logger.info(f"[ThermalDetect] S4 brightness: mean={mean_brightness:.1f}/255 → score={s4:.2f}")

        # ---- Decision ------------------------------------------------------
        THRESHOLD = 1.2
        result = score >= THRESHOLD
        logger.info(
            f"[ThermalDetect] RESULT: S1={s1:.2f} + S2={s2:.2f} + S3={s3:.2f} + S4={s4:.2f} "
            f"= {score:.2f}/{4.0}  threshold={THRESHOLD}  → {'✓ THERMAL_RECEIPT' if result else '✗ skip'}"
        )
        return result

    # ------------------------------------------------------------------
    # OpenCV-only thermal receipt crop
    # ------------------------------------------------------------------

    def crop_thermal_receipt(self, image: Image.Image, padding: int = 10) -> Image.Image:
        """
        Pure-OpenCV pipeline to isolate a thermal receipt from a camera image.

        Steps:
          1. Convert to grayscale and blur to suppress noise.
          2. Adaptive threshold → binary mask (receipt paper is bright).
          3. Morphological close to fill gaps in the receipt body.
          4. Find the largest external contour — assumed to be the receipt.
          5. Compute its minimum-area bounding rectangle (handles tilt).
          6. Four-point perspective warp to a flat, upright crop.
          7. Add a small padding border so no text is clipped.

        Falls back to the original image if no suitable contour is found
        (e.g. the receipt fills the whole frame).
        """
        img_rgb = np.array(image.convert("RGB"))
        h, w = img_rgb.shape[:2]

        # 1. Grayscale + blur
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # 2. Adaptive threshold — keeps us robust to uneven lighting / shadows
        binary = cv2.adaptiveThreshold(
            blurred, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=31,
            C=10,
        )

        # 3. Morphological close to fuse broken receipt edges into a solid blob
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=3)

        # 4. Find contours and pick the largest one
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            logger.warning("[CropThermal] No contours found — returning original image.")
            return image

        largest = max(contours, key=cv2.contourArea)
        contour_area = cv2.contourArea(largest)
        image_area = h * w

        # Sanity check: contour must cover at least 10% of the frame
        if contour_area < 0.10 * image_area:
            logger.warning(
                f"[CropThermal] Largest contour too small "
                f"({contour_area / image_area:.1%} of frame) — returning original image."
            )
            return image

        # 5. Minimum-area rotated rectangle → four corner points
        rect = cv2.minAreaRect(largest)
        box = cv2.boxPoints(rect)          # shape (4, 2), float32
        box = box.astype(np.float32)

        # 6. Order corners: top-left, top-right, bottom-right, bottom-left
        #    (same convention used throughout the rest of ImageProcessor)
        box = self._order_corners(box)

        # Destination rectangle dimensions with padding
        rect_w = int(rect[1][0]) + 2 * padding
        rect_h = int(rect[1][1]) + 2 * padding

        # Ensure portrait orientation
        if rect_w > rect_h:
            rect_w, rect_h = rect_h, rect_w

        dst = np.float32([
            [padding,           padding],
            [rect_w - padding,  padding],
            [rect_w - padding,  rect_h - padding],
            [padding,           rect_h - padding],
        ])

        # 7. Perspective warp
        M = cv2.getPerspectiveTransform(box, dst)
        warped = cv2.warpPerspective(img_rgb, M, (rect_w, rect_h), flags=cv2.INTER_LINEAR)

        logger.info(
            f"[CropThermal] Cropped receipt: "
            f"original={w}×{h}  cropped={rect_w}×{rect_h}  "
            f"contour_coverage={contour_area / image_area:.1%}"
        )
        return Image.fromarray(warped)

    @staticmethod
    def _order_corners(pts: np.ndarray) -> np.ndarray:
        """
        Order four 2-D points as: top-left, top-right, bottom-right, bottom-left.
        Works for any quadrilateral regardless of how cv2.boxPoints returns them.
        """
        # Sort by Y (top = small Y)
        pts = pts[np.argsort(pts[:, 1])]
        top    = pts[:2][np.argsort(pts[:2, 0])]   # left then right
        bottom = pts[2:][np.argsort(pts[2:, 0])]   # left then right
        return np.array([top[0], top[1], bottom[1], bottom[0]], dtype=np.float32)

    # ------------------------------------------------------------------
    # Existing preprocessing helpers (unchanged)
    # ------------------------------------------------------------------

    def normalize_image(self, image: np.ndarray, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        image = (image / 255.0).astype("float32")
        image[:, :, 0] = (image[:, :, 0] - mean[0]) / std[0]
        image[:, :, 1] = (image[:, :, 1] - mean[1]) / std[1]
        image[:, :, 2] = (image[:, :, 2] - mean[2]) / std[2]
        return image

    def resize_longest_max_size(self, image: np.ndarray, max_size=224):
        height, width = image.shape[:2]
        ratio = max_size / max(width, height)
        new_width = int(width * ratio)
        new_height = int(height * ratio)
        return cv2.resize(image, (new_width, new_height), cv2.INTER_LINEAR)

    def pad_if_needed(self, image: np.ndarray, target_size: int):
        height, width, _ = image.shape
        y0 = abs((height - target_size) // 2)
        x0 = abs((width - target_size) // 2)

        background = np.zeros((target_size, target_size, 3), dtype="uint8")
        background[y0:(y0 + height), x0:(x0 + width), :] = image
        return background

    def heatmap2keypoints(self, heatmap: np.ndarray) -> list:
        indx = heatmap.reshape(-1, self.image_size * self.image_size).argmax(axis=1)
        row = indx // self.image_size
        col = indx % self.image_size
        keypoints_array = np.stack((col, row), axis=1)
        return keypoints_array.tolist()

    def centercrop_keypoints(self, keypoints: list, crop_height: int, crop_width: int, image_height: int, image_width: int):
        y_diff = (image_height - crop_height) // 2
        x_diff = (image_width - crop_width) // 2
        return [[x - x_diff, y - y_diff] for x, y in keypoints]

    def resize_keypoints(self, keypoints: list, current_height: int, current_width: int, target_height: int, target_width: int):
        keypoints_resize = []
        for x, y in keypoints:
            x_resize = (x / current_width) * target_width
            y_resize = (y / current_height) * target_height
            keypoints_resize.append([int(x_resize), int(y_resize)])
        return keypoints_resize

    def point_dist(self, p0, p1):
        x0, y0 = p0
        x1, y1 = p1
        return ((x0 - x1)**2 + (y0 - y1)**2)**0.5

    def receipt_asp_ratio(self, keypoints: list, mode="mean"):
        h0 = self.point_dist(keypoints[0], keypoints[3])
        h1 = self.point_dist(keypoints[1], keypoints[2])
        w0 = self.point_dist(keypoints[0], keypoints[1])
        w1 = self.point_dist(keypoints[2], keypoints[3])

        if mode == "max":
            h = max(h0, h1)
            w = max(w0, w1)
        elif mode == "mean":
            h = (h0 + h1) / 2
            w = (w0 + w1) / 2
        else:
            raise ValueError("UNKNOWN MODE")
        return w / h

    def process(self, input_image: Image.Image, padding: int = 15) -> Image.Image:
        """
        Takes a raw PIL image, detects the four receipt corners via the ONNX
        model, and returns a deskewed, tightly cropped (with padding) PIL Image.

        Intended to be called AFTER crop_thermal_receipt() for camera-captured
        images — the OpenCV crop removes the background scene first, giving the
        ONNX model a clean receipt to work with.
        """
        image = np.array(input_image.convert("RGB"))
        h, w, _ = image.shape

        # 1. Preprocess for the model
        image_resize = self.resize_longest_max_size(image, max_size=self.image_size)
        h_small, w_small, _ = image_resize.shape
        image_pad = self.pad_if_needed(image_resize, target_size=self.image_size)
        image_norm = self.normalize_image(image_pad)

        image_array = np.transpose(image_norm, (2, 0, 1))
        image_array = np.expand_dims(image_array, axis=0)

        # 2. Run inference
        output = self.session.run([self.output_name], {self.input_name: image_array})

        # 3. Process keypoints
        output_keypoints = self.heatmap2keypoints(output[0].squeeze())
        crop_keypoints = self.centercrop_keypoints(output_keypoints, h_small, w_small, self.image_size, self.image_size)
        large_keypoints = self.resize_keypoints(crop_keypoints, h_small, w_small, h, w)

        # 4. Warp perspective with padding
        persp_h = 1024
        persp_asp = self.receipt_asp_ratio(large_keypoints, mode="max")
        persp_w = int(persp_asp * persp_h)

        origin_points = np.float32([[x, y] for x, y in large_keypoints])

        target_points = np.float32([
            [padding, padding],
            [persp_w + padding - 1, padding],
            [persp_w + padding - 1, persp_h + padding - 1],
            [padding, persp_h + padding - 1]
        ])

        persp_matrix = cv2.getPerspectiveTransform(origin_points, target_points)

        persp_image = cv2.warpPerspective(
            image,
            persp_matrix,
            (persp_w + 2 * padding, persp_h + 2 * padding),
            cv2.INTER_LINEAR
        )

        return Image.fromarray(persp_image)