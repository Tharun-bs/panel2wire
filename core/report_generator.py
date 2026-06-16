"""
core/report_generator.py
Generates Excel and PDF reports from detection + analysis results.
"""

import io
import logging
from datetime import date

logger = logging.getLogger(__name__)

IEC_TOLERANCES = {
    "MCB":        {"width": (17.5, 0.5),  "height": (85,  1.0), "depth": (68,  1.0)},
    "MCCB":       {"width": (75,   1.0),  "height": (130, 2.0), "depth": (90,  2.0)},
    "VCB":        {"width": (200,  2.0),  "height": (400, 3.0), "depth": (300, 3.0)},
    "ACB":        {"width": (300,  3.0),  "height": (500, 3.0), "depth": (350, 3.0)},
    "CONTACTOR":  {"width": (45,   1.0),  "height": (90,  1.5), "depth": (90,  1.5)},
    "RELAY":      {"width": (35,   0.5),  "height": (40,  0.5), "depth": (50,  0.5)},
    "TRANSFORMER":{"width": (200,  5.0),  "height": (300, 5.0), "depth": (250, 5.0)},
    "MOTOR":      {"width": (200,  3.0),  "height": (300, 3.0), "depth": (400, 5.0)},
    "VFD":        {"width": (100,  2.0),  "height": (200, 2.0), "depth": (150, 2.0)},
    "DEFAULT":    {"width": (60,   1.0),  "height": (100, 2.0), "depth": (80,  2.0)},
}

DEVICE_DESCRIPTIONS = {
    "VCB":        "Vacuum Circuit Breaker",
    "MCCB":       "Moulded Case Circuit Breaker",
    "MCB":        "Miniature Circuit Breaker",
    "ACB":        "Air Circuit Breaker",
    "FUSE":       "HRC Fuse",
    "ISOLATOR":   "Disconnecting Switch / Isolator",
    "CONTACTOR":  "Electromagnetic Contactor",
    "RELAY":      "Protection / Control Relay",
    "OVERLOAD":   "Thermal Overload Relay",
    "TRANSFORMER":"Power Transformer",
    "MOTOR":      "Three-Phase Induction Motor",
    "GENERATOR":  "AC Generator",
    "METER":      "Energy / Power Meter",
    "CT":         "Current Transformer",
    "VT":         "Voltage Transformer",
    "PLC":        "Programmable Logic Controller",
    "VFD":        "Variable Frequency Drive",
    "CAPACITOR":  "Power Factor Correction Capacitor Bank",
    "BUSBAR":     "Distribution Busbar",
    "SWITCH":     "Selector Switch",
    "PUSH_BUTTON":"Push Button",
    "TERMINAL":   "Terminal Block",
    "DOL_STARTER":"Direct-On-Line Motor Starter",
    "STAR_DELTA": "Star-Delta Motor Starter",
}


class ReportGenerator:
    def __init__(self, detections, connections, project_name="Panel2Wire Project"):
        self.detections   = detections
        self.connections  = connections
        self.project_name = project_name
        self.today        = str(date.today())

    def generate_bom_excel(self) -> bytes:
        """Generate Bill of Materials Excel file, return as bytes."""
        try:
            import openpyxl
            from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        except ImportError:
            return b""

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Bill of Materials"

        thin = Border(
            left=Side(style="thin"), right=Side(style="thin"),
            top=Side(style="thin"),  bottom=Side(style="thin"),
        )

        # Title
        ws.merge_cells("A1:H1")
        ws["A1"] = f"BILL OF MATERIALS – {self.project_name}"
        ws["A1"].font      = Font(bold=True, size=13, color="FFFFFF")
        ws["A1"].fill      = PatternFill("solid", fgColor="1E3A5F")
        ws["A1"].alignment = Alignment(horizontal="center")

        ws.merge_cells("A2:H2")
        ws["A2"] = f"Generated: {self.today}  |  Standard: IEC 60947 / IEC 61439  |  Panel2Wire Auto-Detection"
        ws["A2"].alignment = Alignment(horizontal="center")
        ws["A2"].font      = Font(italic=True, size=9)

        # Headers
        headers = ["#", "Tag", "Symbol", "Description", "Type", "Phase", "Voltage", "Rating"]
        for col, h in enumerate(headers, 1):
            cell = ws.cell(row=3, column=col, value=h)
            cell.font      = Font(bold=True, color="FFFFFF")
            cell.fill      = PatternFill("solid", fgColor="2E6DA4")
            cell.alignment = Alignment(horizontal="center")
            cell.border    = thin

        alt = PatternFill("solid", fgColor="EAF2FB")
        for idx, d in enumerate(self.detections, 1):
            row  = idx + 3
            fill = alt if idx % 2 == 0 else PatternFill("solid", fgColor="FFFFFF")
            sym  = d.get("symbol","")
            for col, val in enumerate([
                idx, d.get("tag",""), sym,
                DEVICE_DESCRIPTIONS.get(sym, sym),
                d.get("type",""), d.get("phase","3P"),
                d.get("voltage","415V"), d.get("rating",""),
            ], 1):
                cell = ws.cell(row=row, column=col, value=val)
                cell.fill   = fill
                cell.border = thin
                cell.alignment = Alignment(horizontal="center" if col in (1,) else "left")

        for col, w in enumerate([5, 12, 15, 35, 15, 8, 12, 12], 1):
            ws.column_dimensions[ws.cell(row=1, column=col).column_letter].width = w

        buf = io.BytesIO()
        wb.save(buf)
        return buf.getvalue()

    def generate_wire_list_excel(self) -> bytes:
        """Generate Wire List Excel file."""
        try:
            import openpyxl
            from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        except ImportError:
            return b""

        wb  = openpyxl.Workbook()
        ws  = wb.active
        ws.title = "Wire List"
        thin = Border(
            left=Side(style="thin"), right=Side(style="thin"),
            top=Side(style="thin"),  bottom=Side(style="thin"),
        )

        ws.merge_cells("A1:I1")
        ws["A1"] = f"WIRE LIST / WIRE SCHEDULE – {self.project_name}"
        ws["A1"].font      = Font(bold=True, size=13, color="FFFFFF")
        ws["A1"].fill      = PatternFill("solid", fgColor="1A3A2A")
        ws["A1"].alignment = Alignment(horizontal="center")

        headers = ["Wire No", "Wire ID", "From Device", "From Terminal",
                   "To Device", "To Terminal", "Type", "Cross Section", "Phase"]
        for col, h in enumerate(headers, 1):
            cell = ws.cell(row=2, column=col, value=h)
            cell.font      = Font(bold=True, color="FFFFFF")
            cell.fill      = PatternFill("solid", fgColor="2E7D32")
            cell.alignment = Alignment(horizontal="center")
            cell.border    = thin

        alt = PatternFill("solid", fgColor="E8F5E9")
        for idx, conn in enumerate(self.connections, 1):
            row  = idx + 2
            fill = alt if idx % 2 == 0 else PatternFill("solid", fgColor="FFFFFF")
            wtype = conn.get("wire_type", "POWER")
            xsec  = "4 mm²" if wtype == "POWER" else "1.5 mm²"
            for col, val in enumerate([
                idx, conn.get("wire_id", f"W{idx:03d}"),
                conn.get("from_tag",""), conn.get("from_terminal",""),
                conn.get("to_tag",""),   conn.get("to_terminal",""),
                wtype, xsec, conn.get("phase","3P"),
            ], 1):
                cell = ws.cell(row=row, column=col, value=val)
                cell.fill   = fill
                cell.border = thin
                cell.alignment = Alignment(horizontal="center")

        for col, w in enumerate([8, 12, 15, 14, 15, 14, 10, 13, 8], 1):
            ws.column_dimensions[ws.cell(row=1, column=col).column_letter].width = w

        buf = io.BytesIO()
        wb.save(buf)
        return buf.getvalue()

    def generate_terminal_excel(self) -> bytes:
        """Generate Terminal Allocation Report."""
        try:
            import openpyxl
            from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        except ImportError:
            return b""

        wb  = openpyxl.Workbook()
        ws  = wb.active
        ws.title = "Terminal Report"
        thin = Border(
            left=Side(style="thin"), right=Side(style="thin"),
            top=Side(style="thin"),  bottom=Side(style="thin"),
        )

        ws.merge_cells("A1:F1")
        ws["A1"] = f"TERMINAL ALLOCATION REPORT – {self.project_name}"
        ws["A1"].font      = Font(bold=True, size=13, color="FFFFFF")
        ws["A1"].fill      = PatternFill("solid", fgColor="4A148C")
        ws["A1"].alignment = Alignment(horizontal="center")

        headers = ["Terminal No", "Device Tag", "Terminal Label", "Wire ID", "Connected To", "Description"]
        for col, h in enumerate(headers, 1):
            cell = ws.cell(row=2, column=col, value=h)
            cell.font      = Font(bold=True, color="FFFFFF")
            cell.fill      = PatternFill("solid", fgColor="6A1B9A")
            cell.alignment = Alignment(horizontal="center")
            cell.border    = thin

        TERMINAL_SETS = {
            "3P": ["L1","L2","L3","T1","T2","T3"],
            "1P": ["L","T"],
            "control": ["A1","A2","11","12","14"],
            "DC":  ["+24V","0V","COM"],
        }

        term_no = 1
        row     = 3
        alt     = PatternFill("solid", fgColor="F3E5F5")
        for comp in self.detections:
            phase = comp.get("phase","3P")
            terms = TERMINAL_SETS.get(phase, TERMINAL_SETS["3P"])
            tag   = comp.get("tag","")
            for term in terms:
                fill = alt if term_no % 2 == 0 else PatternFill("solid", fgColor="FFFFFF")
                conn = next(
                    (c for c in self.connections
                     if c.get("from_tag") == tag or c.get("to_tag") == tag), {}
                )
                for col, val in enumerate([
                    term_no, tag, term,
                    conn.get("wire_id",""),
                    conn.get("from_tag","") + "->" + conn.get("to_tag",""),
                    DEVICE_DESCRIPTIONS.get(comp.get("symbol",""), ""),
                ], 1):
                    cell = ws.cell(row=row, column=col, value=val)
                    cell.fill   = fill
                    cell.border = thin
                row     += 1
                term_no += 1

        for col, w in enumerate([12, 14, 14, 12, 25, 35], 1):
            ws.column_dimensions[ws.cell(row=1, column=col).column_letter].width = w

        buf = io.BytesIO()
        wb.save(buf)
        return buf.getvalue()

    def generate_dimensions_excel(self) -> bytes:
        """Generate GD&T Dimensions & Tolerances report."""
        try:
            import openpyxl
            from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        except ImportError:
            return b""

        wb  = openpyxl.Workbook()
        ws  = wb.active
        ws.title = "Dimensions & Tolerances"
        thin = Border(
            left=Side(style="thin"), right=Side(style="thin"),
            top=Side(style="thin"),  bottom=Side(style="thin"),
        )

        ws.merge_cells("A1:I1")
        ws["A1"] = f"DIMENSIONS & TOLERANCES (GD&T) – {self.project_name}"
        ws["A1"].font      = Font(bold=True, size=13, color="FFFFFF")
        ws["A1"].fill      = PatternFill("solid", fgColor="B71C1C")
        ws["A1"].alignment = Alignment(horizontal="center")

        ws.merge_cells("A2:I2")
        ws["A2"] = "Standard: IEC 60947 | NFPA 79 | IEC 61439-1"
        ws["A2"].alignment = Alignment(horizontal="center")
        ws["A2"].font      = Font(italic=True)

        headers = ["#","Tag","Symbol","Width (mm)","+/-W","Height (mm)","+/-H","Depth (mm)","+/-D"]
        for col, h in enumerate(headers, 1):
            cell = ws.cell(row=3, column=col, value=h)
            cell.font      = Font(bold=True, color="FFFFFF")
            cell.fill      = PatternFill("solid", fgColor="C62828")
            cell.alignment = Alignment(horizontal="center")
            cell.border    = thin

        alt = PatternFill("solid", fgColor="FFEBEE")
        for idx, d in enumerate(self.detections, 1):
            sym  = d.get("symbol","DEFAULT")
            tols = IEC_TOLERANCES.get(sym, IEC_TOLERANCES["DEFAULT"])
            row  = idx + 3
            fill = alt if idx % 2 == 0 else PatternFill("solid", fgColor="FFFFFF")
            for col, val in enumerate([
                idx, d.get("tag",""), sym,
                tols["width"][0],  f"+/-{tols['width'][1]}",
                tols["height"][0], f"+/-{tols['height'][1]}",
                tols["depth"][0],  f"+/-{tols['depth'][1]}",
            ], 1):
                cell = ws.cell(row=row, column=col, value=val)
                cell.fill   = fill
                cell.border = thin
                cell.alignment = Alignment(horizontal="center")

        for col, w in enumerate([5,12,18,13,10,14,10,13,10], 1):
            ws.column_dimensions[ws.cell(row=1, column=col).column_letter].width = w

        buf = io.BytesIO()
        wb.save(buf)
        return buf.getvalue()

    def generate_pdf_report(self) -> bytes:
        """Generate combined PDF report."""
        try:
            from reportlab.lib.pagesizes import A4
            from reportlab.lib import colors
            from reportlab.lib.styles import getSampleStyleSheet
            from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
        except ImportError:
            return b""

        buf    = io.BytesIO()
        doc    = SimpleDocTemplate(buf, pagesize=A4)
        styles = getSampleStyleSheet()
        story  = []

        story.append(Paragraph(f"<b>Panel2Wire – Project Report</b>", styles["Title"]))
        story.append(Paragraph(f"Project: {self.project_name} | Date: {self.today}", styles["Normal"]))
        story.append(Paragraph("Standard: IEC 60617 | IEC 61439 | NFPA 79", styles["Normal"]))
        story.append(Spacer(1, 14))

        # BOM table
        story.append(Paragraph("<b>Detected Components – Bill of Materials</b>", styles["Heading2"]))
        bom = [["#","Tag","Symbol","Type","Phase","Voltage","Rating"]]
        for i, d in enumerate(self.detections, 1):
            bom.append([i, d.get("tag",""), d.get("symbol",""),
                        d.get("type",""), d.get("phase","3P"),
                        d.get("voltage","415V"), d.get("rating","")])
        t = Table(bom, colWidths=[25,65,80,90,45,55,60])
        t.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,0), colors.HexColor("#1E3A5F")),
            ("TEXTCOLOR",(0,0),(-1,0),  colors.white),
            ("FONTNAME",(0,0),(-1,0),   "Helvetica-Bold"),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white, colors.HexColor("#EAF2FB")]),
            ("GRID",(0,0),(-1,-1),0.5,  colors.grey),
            ("FONTSIZE",(0,0),(-1,-1),  8),
        ]))
        story.append(t)
        story.append(Spacer(1, 14))

        # Wire list
        story.append(Paragraph("<b>Wire List</b>", styles["Heading2"]))
        wl = [["Wire ID","From","From Term","To","To Term","Type"]]
        for c in self.connections:
            wl.append([c.get("wire_id",""), c.get("from_tag",""), c.get("from_terminal",""),
                       c.get("to_tag",""),   c.get("to_terminal",""), c.get("wire_type","")])
        wt = Table(wl, colWidths=[55,70,70,70,70,55])
        wt.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,0), colors.HexColor("#1A3A2A")),
            ("TEXTCOLOR",(0,0),(-1,0),  colors.white),
            ("FONTNAME",(0,0),(-1,0),   "Helvetica-Bold"),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white, colors.HexColor("#E8F5E9")]),
            ("GRID",(0,0),(-1,-1),0.5,  colors.grey),
            ("FONTSIZE",(0,0),(-1,-1),  8),
        ]))
        story.append(wt)

        doc.build(story)
        return buf.getvalue()
