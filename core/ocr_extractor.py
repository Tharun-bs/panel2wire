"""
core/ocr_extractor.py
OCR text extraction from electrical diagrams.
Extracts: component tags, voltage ratings, wire numbers, terminal labels.
Uses Claude Vision API for accurate electrical text recognition.
"""

import cv2
import numpy as np
import base64
import json
import re
import logging

logger = logging.getLogger(__name__)


class ElectricalOCR:
    """
    Extracts text annotations from SLD images:
    - Component tag numbers (QF1, K1, M1...)
    - Voltage / current ratings
    - Wire numbers
    - Terminal labels
    - Title block information
    """

    def __init__(self):
        pass

    def extract(self, image_bytes: bytes) -> dict:
        """
        Full OCR pipeline.
        Returns structured text extraction results.
        """
        np_arr  = np.frombuffer(image_bytes, np.uint8)
        img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        # Claude Vision OCR
        result = self._claude_ocr(image_bytes, img_bgr)

        # Draw OCR overlay image
        annotated = self._draw_ocr_overlay(img_bgr.copy(), result.get("text_regions", []))
        result["annotated_image"] = annotated

        return result

    # ── Claude Vision OCR ─────────────────────────────────────────────────────

    def _claude_ocr(self, image_bytes: bytes, img_bgr: np.ndarray) -> dict:
        try:
            import anthropic

            b64 = base64.standard_b64encode(image_bytes).decode("utf-8")
            media_type = "image/jpeg" if image_bytes[:3] == b'\xff\xd8\xff' else "image/png"

            h, w = img_bgr.shape[:2]

            prompt = """You are an expert electrical engineer reading a Single Line Diagram (SLD).

Extract ALL text visible in this electrical diagram:

1. Component tags (e.g. QF1, KM1, K1, M1, TR1, VCB, MCCB)
2. Voltage ratings (e.g. 415V, 33kV, 11kV, 230V, 24VDC)
3. Current / power ratings (e.g. 630A, 75kW, 500kVA, 100kVAR)
4. Wire / cable numbers (e.g. W001, C1, L1, L2, L3, N, PE)
5. Terminal numbers (e.g. 1, 2, A1, A2, T1, T2)
6. Title block info (project name, voltage level, frequency)
7. Any other engineering annotations

Return a JSON object with these keys:
{
  "component_tags": [{"tag": "...", "type_hint": "...", "x_frac": 0.0, "y_frac": 0.0}],
  "voltage_ratings": [{"value": "...", "x_frac": 0.0, "y_frac": 0.0}],
  "current_ratings": [{"value": "...", "x_frac": 0.0, "y_frac": 0.0}],
  "wire_numbers": [{"label": "...", "x_frac": 0.0, "y_frac": 0.0}],
  "terminal_labels": [{"label": "...", "x_frac": 0.0, "y_frac": 0.0}],
  "title_info": {"project": "...", "voltage": "...", "frequency": "...", "standard": "..."},
  "all_text": ["list of all text strings found"],
  "text_regions": [{"text": "...", "x_frac": 0.0, "y_frac": 0.0, "category": "tag|voltage|wire|terminal|annotation"}]
}

x_frac and y_frac are positions as fraction of image (0.0 to 1.0).
Respond ONLY with the raw JSON object. No markdown."""

            client = anthropic.Anthropic()
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=2000,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": b64}},
                        {"type": "text",  "text": prompt},
                    ],
                }],
            )

            raw    = re.sub(r"```json|```", "", response.content[0].text.strip()).strip()
            result = json.loads(raw)

            # Convert fraction coords → pixel coords for overlay
            for region in result.get("text_regions", []):
                region["x_px"] = int(region.get("x_frac", 0) * w)
                region["y_px"] = int(region.get("y_frac", 0) * h)

            result["total_text_items"] = len(result.get("all_text", []))
            logger.info(f"OCR extracted {result['total_text_items']} text items")
            return result

        except Exception as exc:
            logger.warning(f"Claude OCR failed: {exc}")
            return self._fallback_ocr(img_bgr)

    # ── Fallback OpenCV OCR ───────────────────────────────────────────────────

    def _fallback_ocr(self, img_bgr: np.ndarray) -> dict:
        """Basic contour-based text region detection as fallback."""
        gray   = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        _, bw  = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        h, w = img_bgr.shape[:2]
        text_regions = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (20 < area < 5000):
                continue
            x, y, bw_, bh_ = cv2.boundingRect(cnt)
            if bw_ > bh_ * 5 and bh_ < 30:  # likely text
                text_regions.append({
                    "text": "TEXT",
                    "x_px": x, "y_px": y,
                    "x_frac": x/w, "y_frac": y/h,
                    "category": "annotation",
                })

        return {
            "component_tags":  [],
            "voltage_ratings": [],
            "current_ratings": [],
            "wire_numbers":    [],
            "terminal_labels": [],
            "title_info":      {"project": "Unknown", "voltage": "415V", "frequency": "50Hz", "standard": "IEC 60617"},
            "all_text":        [],
            "text_regions":    text_regions[:30],
            "total_text_items": len(text_regions),
        }

    # ── OCR Overlay Drawing ───────────────────────────────────────────────────

    def _draw_ocr_overlay(self, img: np.ndarray, text_regions: list) -> np.ndarray:
        """Draw text region highlights on image (yellow boxes like the mechanical POC)."""
        CATEGORY_COLORS = {
            "tag":        (0,   200, 220),   # cyan
            "voltage":    (0,   220, 120),   # green
            "wire":       (50,  50,  220),   # blue
            "terminal":   (180, 100, 220),   # purple
            "annotation": (0,   180, 255),   # orange
        }

        for region in text_regions:
            x  = region.get("x_px", 0)
            y  = region.get("y_px", 0)
            cat = region.get("category", "annotation")
            text = region.get("text", "")
            color = CATEGORY_COLORS.get(cat, (0, 200, 200))

            # Highlight box
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(img, (x - 2, y - th - 4), (x + tw + 4, y + 4), color, 1)

            # Text
            cv2.putText(img, text, (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        return img
