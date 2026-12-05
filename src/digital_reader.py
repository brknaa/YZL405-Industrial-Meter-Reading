import re
import cv2
import numpy as np

try:
    import easyocr
except ImportError:
    easyocr = None


DIGITS_LOOKUP = {
    (1, 1, 1, 0, 1, 1, 1): "0",
    (0, 0, 1, 0, 0, 1, 0): "1",
    (1, 0, 1, 1, 1, 0, 1): "2",
    (1, 0, 1, 1, 0, 1, 1): "3",
    (0, 1, 1, 1, 0, 1, 0): "4",
    (1, 1, 0, 1, 0, 1, 1): "5",
    (1, 1, 0, 1, 1, 1, 1): "6",
    (1, 0, 1, 0, 0, 1, 0): "7",
    (1, 1, 1, 1, 1, 1, 1): "8",
    (1, 1, 1, 1, 0, 1, 1): "9",
}


class DigitalMeterReader:
    """7-Segment Sayaç ve HMI Ekran Okuyucu."""

    def __init__(self, use_gpu: bool = False):
        self.reader = None
        if easyocr is not None:
            self.reader = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)

    @staticmethod
    def extract_display_roi(image: np.ndarray) -> np.ndarray:
        """Dış beyaz arka planı eleyip cihazın içindeki LCD/LED ekran penceresini bulur."""
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # RETR_CCOMP / RETR_TREE ile dış arka planın içindeki kapalı ekran penceresini yakala
        contours, hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        best_box = None
        best_area = 0.0

        if hierarchy is not None:
            for i, cnt in enumerate(contours):
                # Dış çerçeveyi (parent == -1) atla, sadece kapalı iç pencerelere bak
                if hierarchy[0][i][3] == -1:
                    continue
                x, y, bw, bh = cv2.boundingRect(cnt)
                area = bw * bh
                aspect = bw / float(bh + 1e-5)
                if (0.04 * w * h) < area < (0.45 * w * h) and 0.9 <= aspect <= 4.0:
                    if area > best_area:
                        best_area = area
                        best_box = (x, y, bw, bh)

        if best_box is not None:
            x, y, bw, bh = best_box
            pad_left = int(bw * 0.05)
            pad_right = int(bw * 0.12)
            pad_y = int(bh * 0.08)
            x1 = max(0, x + pad_left)
            y1 = max(0, y + pad_y)
            x2 = min(w, x + bw - pad_right)
            y2 = min(h, y + bh - pad_y)
            if (x2 - x1) > 20 and (y2 - y1) > 12:
                return image[y1:y2, x1:x2]

        return image

    @staticmethod
    def decode_7segment(roi: np.ndarray) -> tuple[float | None, str, np.ndarray]:
        """7-segment ekranlardaki rakamları kontur ve segment doluluk oranıyla çözer."""
        h, w = roi.shape[:2]
        scale = 450.0 / max(h, w)
        resized = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        norm_gray = clahe.apply(gray)

        thresh = cv2.adaptiveThreshold(
            norm_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rh, rw = closed.shape

        digit_boxes = []
        dot_boxes = []

        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            if (0.25 * rh) <= bh <= (0.88 * rh) and (0.03 * rw) <= bw <= (0.35 * rw):
                digit_boxes.append((x, y, bw, bh))
            elif (0.02 * rh) <= bh <= (0.18 * rh) and (0.01 * rw) <= bw <= (0.09 * rw):
                dot_boxes.append((x, y, bw, bh))

        if not digit_boxes:
            return None, "", closed

        max_h = max(b[3] for b in digit_boxes)
        digit_boxes = [b for b in digit_boxes if b[3] >= 0.72 * max_h]
        digit_boxes.sort(key=lambda b: b[0])

        vis_debug = cv2.cvtColor(closed, cv2.COLOR_GRAY2BGR)
        decoded_chars = []

        for idx, (x, y, bw, bh) in enumerate(digit_boxes):
            cv2.rectangle(vis_debug, (x, y), (x + bw, y + bh), (0, 255, 0), 2)

            if (bw / float(bh)) < 0.36:
                decoded_chars.append("1")
            else:
                seg_w = max(2, int(bw * 0.28))
                seg_h = max(2, int(bh * 0.16))
                half_h = bh // 2

                segments = [
                    closed[y : y + seg_h, x + seg_w : x + bw - seg_w],
                    closed[y + seg_h : y + half_h, x : x + seg_w],
                    closed[y + seg_h : y + half_h, x + bw - seg_w : x + bw],
                    closed[y + half_h - seg_h // 2 : y + half_h + seg_h // 2, x + seg_w : x + bw - seg_w],
                    closed[y + half_h : y + bh - seg_h, x : x + seg_w],
                    closed[y + half_h : y + bh - seg_h, x + bw - seg_w : x + bw],
                    closed[y + bh - seg_h : y + bh, x + seg_w : x + bw - seg_w],
                ]

                state = []
                for seg in segments:
                    if seg.size == 0:
                        state.append(0)
                    else:
                        fill_ratio = cv2.countNonZero(seg) / float(seg.size)
                        state.append(1 if fill_ratio > 0.40 else 0)

                digit = DIGITS_LOOKUP.get(tuple(state), "?")
                decoded_chars.append(digit)

            if idx < len(digit_boxes) - 1:
                next_x = digit_boxes[idx + 1][0]
                for dx, dy, dw, dh in dot_boxes:
                    if (x + bw - 5) <= dx <= (next_x + 5) and (y + int(bh * 0.60)) <= dy <= (y + bh + 12):
                        decoded_chars.append(".")
                        cv2.rectangle(vis_debug, (dx, dy), (dx + dw, dy + dh), (0, 165, 255), 2)
                        break

        raw_str = "".join(decoded_chars)
        clean_str = raw_str.replace("?", "")
        match = re.search(r"\d+(?:\.\d+)?", clean_str)
        if match and "?" not in raw_str:
            return float(match.group()), raw_str, vis_debug

        return None, raw_str, vis_debug

    def read_hmi_ocr(self, roi: np.ndarray) -> tuple[float | None, str, float, np.ndarray]:
        """HMI paneller ve standart fontlu ekranlar için CLAHE + EasyOCR okuma."""
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        vis_debug = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

        if self.reader is None:
            return None, "", 0.0, vis_debug

        results = self.reader.readtext(enhanced, allowlist="0123456789.-,", mag_ratio=1.5)
        best_val = None
        best_text = ""
        best_score = -1.0
        best_conf = 0.0

        for box_pts, text, conf in results:
            cleaned = text.strip().replace(",", ".").replace(" ", "")
            match = re.search(r"-?\d+(?:\.\d+)?", cleaned)
            if not match:
                continue

            pts = np.array(box_pts, dtype=np.float32)
            box_h = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
            score = (box_h ** 2) * float(conf)

            if score > best_score:
                best_score = score
                best_val = float(match.group())
                best_text = match.group()
                best_conf = float(conf)

        return best_val, best_text, best_conf, vis_debug

    def read_value(
        self,
        image: np.ndarray,
        mode: str = "7-Segment Sayaç (CV)",
        auto_crop: bool = True,
    ) -> dict:
        roi = self.extract_display_roi(image) if auto_crop else image

        if mode == "7-Segment Sayaç (CV)":
            val, raw_txt, debug_img = self.decode_7segment(roi)
            if val is None:
                val, raw_txt, conf, debug_img = self.read_hmi_ocr(roi)
                return {
                    "value": val,
                    "raw_text": raw_txt,
                    "confidence": round(conf, 4),
                    "method": "HMI/OCR Yedek Motor",
                    "debug_img": debug_img,
                }
            return {
                "value": val,
                "raw_text": raw_txt,
                "confidence": 0.98,
                "method": "7-Segment Geometrik Çözücü",
                "debug_img": debug_img,
            }

        val, raw_txt, conf, debug_img = self.read_hmi_ocr(roi)
        return {
            "value": val,
            "raw_text": raw_txt,
            "confidence": round(conf, 4),
            "method": "CLAHE + EasyOCR (HMI)",
            "debug_img": debug_img,
        }