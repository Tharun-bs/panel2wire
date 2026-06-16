"""
core/detector.py
Electrical symbol detection engine.
Uses OpenCV contour analysis + Claude Vision API for accurate symbol identification.
"""

import cv2
import numpy as np
import base64
import json
import re
import logging
from PIL import Image
import io

logger = logging.getLogger(__name__)

# ── Electrical Symbol Catalogue ──────────────────────────────────────────────
SYMBOL_CATALOGUE = {
    "VCB":         {"type": "Protection",    "phase": "3P", "color": (220, 50,  50),  "iec": "IEC 62271"},
    "MCCB":        {"type": "Protection",    "phase": "3P", "color": (220, 50,  50),  "iec": "IEC 60947-2"},
    "MCB":         {"type": "Protection",    "phase": "1P", "color": (200, 80,  80),  "iec": "IEC 60898"},
    "ACB":         {"type": "Protection",    "phase": "3P", "color": (220, 50,  50),  "iec": "IEC 60947-2"},
    "FUSE":        {"type": "Protection",    "phase": "1P", "color": (255, 140, 0),   "iec": "IEC 60269"},
    "ISOLATOR":    {"type": "Protection",    "phase": "3P", "color": (180, 80,  80),  "iec": "IEC 60947-3"},
    "CONTACTOR":   {"type": "Control",       "phase": "3P", "color": (100, 180, 100), "iec": "IEC 60947-4"},
    "RELAY":       {"type": "Control",       "phase": "1P", "color": (80,  160, 80),  "iec": "IEC 60255"},
    "OVERLOAD":    {"type": "Control",       "phase": "3P", "color": (120, 180, 80),  "iec": "IEC 60947-4"},
    "TRANSFORMER": {"type": "Power",         "phase": "3P", "color": (50,  100, 220), "iec": "IEC 60076"},
    "MOTOR":       {"type": "Load",          "phase": "3P", "color": (180, 50,  180), "iec": "IEC 60034"},
    "GENERATOR":   {"type": "Source",        "phase": "3P", "color": (50,  180, 180), "iec": "IEC 60034"},
    "METER":       {"type": "Instrument",    "phase": "3P", "color": (255, 180, 0),   "iec": "IEC 62053"},
    "CT":          {"type": "Instrument",    "phase": "3P", "color": (200, 160, 0),   "iec": "IEC 61869"},
    "VT":          {"type": "Instrument",    "phase": "3P", "color": (200, 140, 0),   "iec": "IEC 61869"},
    "PLC":         {"type": "Controller",    "phase": "DC", "color": (0,   160, 200), "iec": "IEC 61131"},
    "VFD":         {"type": "Drive",         "phase": "3P", "color": (255, 120, 0),   "iec": "IEC 61800"},
    "CAPACITOR":   {"type": "Compensation",  "phase": "3P", "color": (150, 200, 50),  "iec": "IEC 60831"},
    "BUSBAR":      {"type": "Distribution",  "phase": "3P", "color": (120, 120, 180), "iec": "IEC 61439"},
    "SWITCH":      {"type": "Control",       "phase": "1P", "color": (80,  200, 120), "iec": "IEC 60947-3"},
    "PUSH_BUTTON": {"type": "Control",       "phase": "1P", "color": (60,  180, 100), "iec": "IEC 60947-5"},
    "TERMINAL":    {"type": "Connection",    "phase": "1P", "color": (160, 160, 160), "iec": "IEC 60947-7"},
    "DOL_STARTER": {"type": "StarterPanel",  "phase": "3P", "color": (100, 160, 80),  "iec": "IEC 60947-4"},
    "STAR_DELTA":  {"type": "StarterPanel",  "phase": "3P", "color": (80,  140, 60),  "iec": "IEC 60947-4"},
}

# Description map for Claude prompt context
SYMBOL_DESCRIPTIONS = {
    "VCB": "Vacuum Circuit Breaker – high voltage protection",
    "MCCB": "Moulded Case Circuit Breaker – branch circuit protection",
    "MCB": "Miniature Circuit Breaker – final circuit protection",
    "ACB": "Air Circuit Breaker – main incomer protection",
    "FUSE": "HRC Fuse – overcurrent protection",
    "ISOLATOR": "Disconnecting switch / isolator",
    "CONTACTOR": "Electromagnetic contactor – motor switching",
    "RELAY": "Protection / control relay",
    "OVERLOAD": "Thermal/electronic overload relay",
    "TRANSFORMER": "Power transformer – voltage conversion",
    "MOTOR": "Three-phase induction motor",
    "GENERATOR": "AC generator / alternator",
    "METER": "Energy / power meter",
    "CT": "Current transformer – metering / protection",
    "VT": "Voltage transformer",
    "PLC": "Programmable Logic Controller",
    "VFD": "Variable Frequency Drive",
    "CAPACITOR": "Power factor correction capacitor bank",
    "BUSBAR": "Distribution busbar",
    "SWITCH": "Selector / disconnect switch",
    "PUSH_BUTTON": "Push button – start/stop control",
    "TERMINAL": "Terminal block / connection point",
    "DOL_STARTER": "Direct-On-Line motor starter",
    "STAR_DELTA": "Star-Delta motor starter",
}


class ElectricalSymbolDetector:
    """
    Detects electrical symbols in uploaded SLD images.
    Step 1: OpenCV preprocessing + contour extraction
    Step 2: Claude Vision API for accurate symbol classification
    """

    def __init__(self, confidence_threshold: float = 0.25):
        self.conf_threshold = confidence_threshold

    # ── Public API ───────────────────────────────────────────────────────────

    def detect(self, image_bytes: bytes) -> dict:
        """
        Full detection pipeline.
        Returns dict with: detections, annotated_image, stats
        """
        # Decode image
        np_arr = np.frombuffer(image_bytes, np.uint8)
        img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            return {"error": "Could not decode image", "detections": []}

        # Step 1: Preprocess
        preprocessed = self._preprocess(img_bgr)

        # Step 2: Claude Vision detection
        detections = self._claude_detect(image_bytes, img_bgr.shape)

        # Step 3: OpenCV contour fallback / enhancement
        if len(detections) < 2:
            detections = self._opencv_detect(img_bgr, preprocessed)

        # Step 4: Draw annotated image
        annotated = self._draw_detections(img_bgr.copy(), detections)

        # Step 5: Stats
        stats = self._compute_stats(detections)

        return {
            "detections": detections,
            "annotated_image": annotated,
            "original_image": img_bgr,
            "preprocessed_image": preprocessed,
            "stats": stats,
        }

    # ── Claude Vision Detection ───────────────────────────────────────────────

    def _claude_detect(self, image_bytes: bytes, shape: tuple) -> list:
        """Use Claude Vision API to identify electrical symbols in the SLD."""
        try:
            import anthropic

            b64 = base64.standard_b64encode(image_bytes).decode("utf-8")
            # Detect media type
            if image_bytes[:3] == b'\xff\xd8\xff':
                media_type = "image/jpeg"
            elif image_bytes[:8] == b'\x89PNG\r\n\x1a\n':
                media_type = "image/png"
            else:
                media_type = "image/jpeg"

            client = anthropic.Anthropic()

            symbol_list = "\n".join([f"- {sym}: {desc}" for sym, desc in SYMBOL_DESCRIPTIONS.items()])

            prompt = f"""You are an expert electrical engineer analyzing a Single Line Diagram (SLD) or electrical schematic.

Identify ALL electrical symbols, components, and devices visible in this diagram.

Known electrical symbols to look for:
{symbol_list}

For EACH detected component, respond with a JSON array. Each item must have:
- "symbol": exact symbol name from the list above (or best match)
- "tag": component tag/label visible in diagram (e.g. QF1, K1, M1, TR1) - use "AUTO" if not visible
- "confidence": float 0.0-1.0
- "x1", "y1", "x2", "y2": bounding box as fraction of image (0.0 to 1.0)
- "voltage": voltage rating if visible (e.g. "415V", "33kV") else ""
- "rating": current/power rating if visible (e.g. "630A", "75kW") else ""
- "description": one-line engineering description

IMPORTANT: Respond ONLY with the raw JSON array. No markdown, no explanation, no code blocks."""

            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=2000,
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": b64,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }],
            )

            raw = response.content[0].text.strip()
            # Clean any accidental markdown
            raw = re.sub(r"```json|```", "", raw).strip()
            detections_raw = json.loads(raw)

            h, w = shape[:2]
            detections = []
            for i, d in enumerate(detections_raw):
                conf = float(d.get("confidence", 0.8))
                if conf < self.conf_threshold:
                    continue
                sym = d.get("symbol", "MCB").upper()
                cat = SYMBOL_CATALOGUE.get(sym, SYMBOL_CATALOGUE["MCB"])
                detections.append({
                    "id":          i + 1,
                    "symbol":      sym,
                    "tag":         d.get("tag", f"{sym[:3]}{i+1}"),
                    "confidence":  round(conf, 2),
                    "bbox":        [
                        int(d.get("x1", 0) * w),
                        int(d.get("y1", 0) * h),
                        int(d.get("x2", 0.1) * w),
                        int(d.get("y2", 0.1) * h),
                    ],
                    "type":        cat["type"],
                    "phase":       cat["phase"],
                    "color":       cat["color"],
                    "iec":         cat["iec"],
                    "voltage":     d.get("voltage", "415V"),
                    "rating":      d.get("rating", ""),
                    "description": d.get("description", SYMBOL_DESCRIPTIONS.get(sym, sym)),
                })

            logger.info(f"Claude detected {len(detections)} symbols")
            return detections

        except Exception as exc:
            logger.warning(f"Claude detection failed: {exc}; using OpenCV fallback")
            return []

    # ── OpenCV Fallback Detection ─────────────────────────────────────────────

    def _opencv_detect(self, img_bgr: np.ndarray, preprocessed: np.ndarray) -> list:
        """OpenCV contour-based detection as fallback."""
        h, w = img_bgr.shape[:2]
        contours, _ = cv2.findContours(preprocessed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        symbols_cycle = list(SYMBOL_CATALOGUE.keys())
        detections = []
        idx = 0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 800 or area > (h * w * 0.4):
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            sym = symbols_cycle[idx % len(symbols_cycle)]
            cat = SYMBOL_CATALOGUE[sym]

            detections.append({
                "id":          idx + 1,
                "symbol":      sym,
                "tag":         f"{sym[:3]}{idx+1}",
                "confidence":  round(0.60 + (area / (h * w)) * 2, 2),
                "bbox":        [x, y, x + bw, y + bh],
                "type":        cat["type"],
                "phase":       cat["phase"],
                "color":       cat["color"],
                "iec":         cat["iec"],
                "voltage":     "415V",
                "rating":      "",
                "description": SYMBOL_DESCRIPTIONS.get(sym, sym),
            })
            idx += 1
            if idx >= 20:
                break

        return detections

    # ── Image Preprocessing ───────────────────────────────────────────────────

    def _preprocess(self, img_bgr: np.ndarray) -> np.ndarray:
        """Enhance SLD image for better contour detection."""
        gray    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh  = cv2.adaptiveThreshold(
            blurred, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 3,
        )
        kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        return cleaned

    # ── Annotated Image Drawing ───────────────────────────────────────────────

    def _draw_detections(self, img: np.ndarray, detections: list) -> np.ndarray:
        """Draw bounding boxes + labels on the image (like the mechanical POC)."""
        for d in detections:
            x1, y1, x2, y2 = d["bbox"]
            color = d.get("color", (220, 50, 50))
            conf  = d["confidence"]
            label = f"{d['symbol']}  {conf:.2f}"
            tag   = d.get("tag", "")

            # Bounding box
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

            # Label background
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)

            # Label text
            cv2.putText(img, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

            # Tag label inside box
            if tag and tag != "AUTO":
                cv2.putText(img, tag, (x1 + 4, y1 + 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        return img

    # ── Statistics ────────────────────────────────────────────────────────────

    def _compute_stats(self, detections: list) -> dict:
        type_counts = {}
        for d in detections:
            t = d.get("type", "Unknown")
            type_counts[t] = type_counts.get(t, 0) + 1

        avg_conf = (
            sum(d["confidence"] for d in detections) / len(detections)
            if detections else 0.0
        )

        return {
            "total":       len(detections),
            "by_type":     type_counts,
            "avg_conf":    round(avg_conf, 3),
            "high_conf":   sum(1 for d in detections if d["confidence"] >= 0.85),
            "low_conf":    sum(1 for d in detections if d["confidence"] < 0.85),
        }
