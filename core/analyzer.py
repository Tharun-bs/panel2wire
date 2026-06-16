"""
core/analyzer.py
Connection analysis, 3-line generation, control diagram, wire list generation.
Uses Claude API for intelligent connection tracing.
"""

import json
import re
import logging
import math
import numpy as np
import cv2

logger = logging.getLogger(__name__)

PHASE_COLORS_BGR = {
    "R": (50,  50,  220),
    "Y": (0,   200, 220),
    "B": (220, 50,  50),
    "N": (60,  60,  60),
}

PHASE_COLORS_HEX = {
    "R": "#E53935",
    "Y": "#FDD835",
    "B": "#1E88E5",
    "N": "#212121",
}


class ConnectionAnalyzer:
    """
    Analyses electrical connections from detected symbols.
    Builds connection graph → generates 3-line diagram image.
    """

    def __init__(self, detections: list, image_shape: tuple):
        self.detections  = detections
        self.h, self.w   = image_shape[:2]
        self.connections = []

    # ── Connection Analysis (Claude) ─────────────────────────────────────────

    def analyze_connections(self) -> list:
        """Use Claude API to determine electrical connections between symbols."""
        if not self.detections:
            return []
        try:
            import anthropic

            comp_list = "\n".join([
                f"  {d['id']}. {d['tag']} [{d['symbol']}] – {d['type']} – {d.get('voltage','')} {d.get('rating','')}"
                for d in self.detections
            ])

            prompt = f"""You are an expert electrical engineer.
Given these detected electrical components from a Single Line Diagram:

{comp_list}

Determine the most likely electrical connections between them based on:
- Standard SLD power flow (source → transformer → breaker → contactor → motor)
- Control logic (relay coil → auxiliary contacts)
- Industrial wiring practices

Return a JSON array. Each item:
- "wire_id": "W001" format
- "from_id": component id number
- "from_tag": tag string
- "from_terminal": terminal name (e.g. T1, L1, A1)
- "to_id": component id
- "to_tag": tag string
- "to_terminal": terminal name
- "wire_type": "POWER" | "CONTROL" | "INSTRUMENT"
- "phase": "3P" | "1P" | "DC"
- "description": brief description

Respond ONLY with the raw JSON array. No markdown."""

            client = anthropic.Anthropic()
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=2000,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = re.sub(r"```json|```", "", response.content[0].text.strip()).strip()
            self.connections = json.loads(raw)
            logger.info(f"Analyzed {len(self.connections)} connections")
        except Exception as exc:
            logger.warning(f"Connection analysis failed: {exc}; using heuristic")
            self.connections = self._heuristic_connections()

        return self.connections

    def _heuristic_connections(self) -> list:
        """Build sequential connections as fallback."""
        conns = []
        for i in range(len(self.detections) - 1):
            src = self.detections[i]
            dst = self.detections[i + 1]
            conns.append({
                "wire_id":       f"W{i+1:03d}",
                "from_id":       src["id"],
                "from_tag":      src["tag"],
                "from_terminal": "T1",
                "to_id":         dst["id"],
                "to_tag":        dst["tag"],
                "to_terminal":   "L1",
                "wire_type":     "POWER" if src["type"] in ("Protection","Power","Distribution") else "CONTROL",
                "phase":         "3P",
                "description":   f"{src['tag']} → {dst['tag']}",
            })
        return conns

    # ── Three-Line Diagram Image Generator ───────────────────────────────────

    def generate_three_line_image(self) -> np.ndarray:
        """
        Generate a clean three-line diagram as a numpy image.
        Shows R / Y / B phase rails with components placed on each.
        """
        img_h, img_w = 700, 900
        img = np.ones((img_h, img_w, 3), dtype=np.uint8) * 30  # dark bg

        # Filter power-path components
        power_types = {"Protection","Power","Load","Instrument","Distribution","Drive","StarterPanel","Compensation","Source"}
        power_comps = [d for d in self.detections if d.get("type","") in power_types]
        if not power_comps:
            power_comps = self.detections

        # Phase rails X positions
        rail_x = {"R": 160, "Y": 260, "B": 360}
        top_y, bottom_y = 60, img_h - 60
        comp_h = max(40, (bottom_y - top_y) // max(len(power_comps), 1))

        # Draw phase labels at top
        for phase, x in rail_x.items():
            color = PHASE_COLORS_BGR[phase]
            cv2.putText(img, phase, (x - 8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # Draw N rail
        n_x = 480
        cv2.line(img, (n_x, top_y), (n_x, bottom_y), PHASE_COLORS_BGR["N"], 2)
        cv2.putText(img, "N", (n_x - 8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150,150,150), 2)

        # Draw components row by row
        y_cursor = top_y + 20
        for comp in power_comps:
            is_3p = comp.get("phase","3P") == "3P"
            sym   = comp.get("symbol","MCB")
            tag   = comp.get("tag","")
            color_dict = comp.get("color", (220,50,50))

            for phase, x in rail_x.items():
                ph_color = PHASE_COLORS_BGR[phase]
                if not is_3p and phase != "R":
                    # 1P: draw through line
                    cv2.line(img, (x, y_cursor - 5), (x, y_cursor + comp_h - 10), ph_color, 2)
                    continue

                # Draw symbol box
                bx1, by1 = x - 18, y_cursor
                bx2, by2 = x + 18, y_cursor + 30
                cv2.rectangle(img, (bx1, by1), (bx2, by2), ph_color, 2)

                # Symbol abbreviation inside box
                abbr = sym[:2]
                cv2.putText(img, abbr, (bx1 + 3, by1 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, ph_color, 1)

                # Wire in
                cv2.line(img, (x, y_cursor - 5), (x, by1), ph_color, 2)
                # Wire out
                cv2.line(img, (x, by2), (x, y_cursor + comp_h - 5), ph_color, 2)

            # Tag label on right
            cv2.putText(img, f"{tag}", (rail_x["B"] + 30, y_cursor + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)
            cv2.putText(img, f"[{sym}]", (rail_x["B"] + 30, y_cursor + 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (140, 140, 140), 1)

            y_cursor += comp_h

        # Title
        cv2.putText(img, "THREE-LINE DIAGRAM  (Auto-Generated)", (20, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        return img

    # ── Control Diagram Image Generator ──────────────────────────────────────

    def generate_control_diagram_image(self) -> np.ndarray:
        """Generate a ladder/control wiring diagram image."""
        img_h, img_w = 600, 700
        img = np.ones((img_h, img_w, 3), dtype=np.uint8) * 30

        L_x, N_x = 60, 600
        top_y = 50

        # Live and neutral rails
        cv2.line(img, (L_x, top_y), (L_x, img_h - 40), (50, 50, 220), 3)
        cv2.line(img, (N_x, top_y), (N_x, img_h - 40), (60, 60, 60), 3)
        cv2.putText(img, "L", (L_x - 15, top_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50,50,220), 2)
        cv2.putText(img, "N", (N_x - 10, top_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150,150,150), 2)

        ctrl_comps = [d for d in self.detections
                      if d.get("type","") in ("Control","StarterPanel","Drive")]

        rung_y = top_y + 40
        rung_gap = 70
        rungs = []

        # STOP rung
        rungs.append(("STOP", "NC", (0, 180, 80)))
        # START rung
        rungs.append(("START", "NO", (0, 220, 100)))

        for comp in ctrl_comps[:4]:
            rungs.append((comp.get("tag","K"), "AUX", comp.get("color",(100,180,100))))
            rungs.append((comp.get("tag","K") + " COIL", "COIL", comp.get("color",(100,180,100))))

        rungs.append(("TRIP", "NO", (50, 50, 220)))

        for (label, rung_type, color) in rungs:
            if rung_y > img_h - 60:
                break

            # Horizontal rung
            cv2.line(img, (L_x, rung_y), (N_x, rung_y), (80, 80, 80), 1)

            # Contact or coil symbol
            cx = (L_x + N_x) // 2 - 40
            if rung_type == "COIL":
                # Circle coil
                cv2.circle(img, (cx + 20, rung_y), 12, color, 2)
                cv2.putText(img, label[:8], (cx - 30, rung_y - 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1)
            elif rung_type == "NC":
                # NC contact (diagonal slash)
                cv2.rectangle(img, (cx, rung_y - 10), (cx + 30, rung_y + 10), color, 2)
                cv2.line(img, (cx, rung_y - 10), (cx + 30, rung_y + 10), (50, 50, 220), 1)
                cv2.putText(img, label, (cx - 20, rung_y - 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1)
            else:
                # NO contact
                cv2.rectangle(img, (cx, rung_y - 10), (cx + 30, rung_y + 10), color, 2)
                cv2.putText(img, label, (cx - 20, rung_y - 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1)

            rung_y += rung_gap

        cv2.putText(img, "CONTROL WIRING DIAGRAM  (Auto-Generated)", (20, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
        return img

    # ── Panel Wiring Image ────────────────────────────────────────────────────

    def generate_panel_wiring_image(self) -> np.ndarray:
        """Generate a panel wiring layout image."""
        img_h, img_w = 600, 900
        img = np.ones((img_h, img_w, 3), dtype=np.uint8) * 25

        cols   = 4
        cell_w = 180
        cell_h = 90
        start_x, start_y = 30, 60
        term_y = img_h - 80

        for idx, comp in enumerate(self.detections):
            col = idx % cols
            row = idx // cols
            x   = start_x + col * cell_w
            y   = start_y + row * cell_h

            if y + cell_h > term_y - 20:
                break

            c = comp.get("color", (120, 120, 180))

            # Device box
            cv2.rectangle(img, (x, y), (x + cell_w - 15, y + cell_h - 15), c, 2)

            # Symbol
            cv2.putText(img, comp.get("symbol","")[:6], (x + 5, y + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1)
            cv2.putText(img, comp.get("tag",""),        (x + 5, y + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200,200,200), 1)
            cv2.putText(img, comp.get("voltage",""),    (x + 5, y + 56),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (150,150,150), 1)

            # Wire down to terminal strip (3 phase wires)
            for ph_i, ph_color in enumerate([(50,50,220),(0,200,220),(220,50,50)]):
                wx = x + 20 + ph_i * 18
                cv2.line(img, (wx, y + cell_h - 15), (wx, term_y), ph_color, 1)

        # Terminal strip
        cv2.rectangle(img, (start_x, term_y), (img_w - 20, term_y + 30), (120,120,120), 2)
        cv2.putText(img, "TERMINAL STRIP", (start_x + 5, term_y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180,180,180), 1)

        cv2.putText(img, "PANEL WIRING DIAGRAM  (Auto-Generated)", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1)
        return img
