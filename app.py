"""
app.py — Panel2Wire: AI-Based Electrical SLD Analyzer
=======================================================
Streamlit web application.
Matches the mechanical POC layout exactly, adapted for electrical diagrams.

Layout:
  LEFT SIDEBAR  — Upload, confidence slider, filter, instructions
  MAIN AREA     — Standards text box + 5 tabs:
                  1. Symbol Detection
                  2. OCR Extraction
                  3. Connection Analysis
                  4. Summary Dashboard
                  5. Standards Evaluation

Run:
    streamlit run app.py
"""

import streamlit as st
import numpy as np
import cv2
from PIL import Image
import io
import json
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from core.detector            import ElectricalSymbolDetector, SYMBOL_CATALOGUE
from core.analyzer            import ConnectionAnalyzer
from core.ocr_extractor       import ElectricalOCR
from core.standards_evaluator import StandardsEvaluator
from core.report_generator    import ReportGenerator

# ── Page Config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Panel2Wire – AI Electrical Diagram Analyzer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS (matches the mechanical POC clean white style) ─────────────────

st.markdown("""
<style>
/* Main header */
.main-header {
    font-size: 2.2rem;
    font-weight: 800;
    color: #1a1a2e;
    margin-bottom: 0.2rem;
}
.sub-header {
    color: #555;
    font-size: 0.95rem;
    margin-bottom: 1.5rem;
}
/* Step headings */
.step-header {
    font-size: 1.6rem;
    font-weight: 700;
    color: #1a1a2e;
    margin: 1rem 0 0.5rem 0;
}
/* Metric cards */
.metric-card {
    background: #f8f9fa;
    border: 1px solid #e0e0e0;
    border-radius: 8px;
    padding: 1rem;
    text-align: center;
}
/* Status badges */
.badge-pass    { background:#d4edda; color:#155724; padding:3px 10px; border-radius:12px; font-weight:600; }
.badge-warning { background:#fff3cd; color:#856404; padding:3px 10px; border-radius:12px; font-weight:600; }
.badge-fail    { background:#f8d7da; color:#721c24; padding:3px 10px; border-radius:12px; font-weight:600; }
/* Detection table */
.det-table th { background:#1E3A5F; color:white; padding:6px 12px; }
.det-table td { padding:5px 12px; border-bottom:1px solid #eee; }
.det-table tr:nth-child(even) { background:#f5f8ff; }
/* Divider */
hr { border: none; border-top: 1px solid #e0e0e0; margin: 1.5rem 0; }
/* Section card */
.section-card {
    background: white;
    border: 1px solid #e0e0e0;
    border-radius: 8px;
    padding: 1.2rem;
    margin-bottom: 1rem;
}
</style>
""", unsafe_allow_html=True)

# ── Session State Initialisation ──────────────────────────────────────────────

for key in ["detections","connections","ocr_result","standards_result",
            "annotated_img","three_line_img","control_img","panel_img",
            "original_bytes","processed"]:
    if key not in st.session_state:
        st.session_state[key] = None

# ── Helpers ───────────────────────────────────────────────────────────────────

def np_to_pil(img_bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

def pil_bytes(img: Image.Image, fmt="PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()

def confidence_color(c: float) -> str:
    if c >= 0.85: return "🟢"
    if c >= 0.60: return "🟡"
    return "🔴"

# ═════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## ⚡ Project Modules & Controls")
    st.markdown("---")

    # ── Upload ───────────────────────────────────────────────────────────────
    st.markdown("### 📁 Upload Drawing")
    st.markdown("**Upload Electrical SLD / Schematic**")

    uploaded = st.file_uploader(
        "Upload Electrical Diagram",
        type=["jpg","jpeg","png","pdf"],
        label_visibility="collapsed",
    )

    # ── Confidence Slider ─────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### ⚙️ Detection Settings")
    conf_thresh = st.slider(
        "Detection Confidence Threshold",
        min_value=0.05, max_value=0.95,
        value=0.10, step=0.05,
        help="Lower = detect more symbols (may include false positives)",
    )
    st.markdown(f"**{conf_thresh:.2f}**", unsafe_allow_html=True)

    # ── Filter ────────────────────────────────────────────────────────────────
    sym_types = ["All"] + sorted({v["type"] for v in SYMBOL_CATALOGUE.values()})
    filter_type = st.selectbox("Filter Symbol Type (Optional)", sym_types)

    # ── Process Button ────────────────────────────────────────────────────────
    st.markdown("---")
    process_btn = st.button(
        "⚡  Analyze Electrical Diagram",
        use_container_width=True,
        type="primary",
        disabled=(uploaded is None),
    )

    # ── Instructions ─────────────────────────────────────────────────────────
    st.markdown("---")
    with st.expander("📋  Instructions / Tips"):
        st.markdown("""
**How to use Panel2Wire:**

1. **Upload** your electrical SLD (JPG/PNG)
2. Paste **IEC/NFPA standards** in the text box
3. Click **Analyze Electrical Diagram**
4. Navigate the **5 analysis tabs**:
   - Symbol Detection
   - OCR Extraction
   - Connection Analysis
   - Summary Dashboard
   - Standards Evaluation

**Supported diagrams:**
- Single Line Diagrams (SLD)
- Three-line diagrams
- Control panel schematics
- Motor starter circuits
- MCC layouts

**Output files:**
- Annotated diagram (PNG)
- Bill of Materials (Excel)
- Wire List (Excel)
- Terminal Report (Excel)
- GD&T Dimensions (Excel)
- Full Report (PDF)
- DXF CAD file
""")

# ═════════════════════════════════════════════════════════════════════════════
# MAIN AREA
# ═════════════════════════════════════════════════════════════════════════════

# ── App Header ────────────────────────────────────────────────────────────────
st.markdown("""
<div style="display:flex;align-items:center;gap:14px;margin-bottom:0.3rem">
  <span style="font-size:2.4rem">⚡</span>
  <span class="main-header">Panel2Wire — AI-Based Electrical SLD Analyzer</span>
</div>
<p class="sub-header">
  Automated Symbol Detection &nbsp;•&nbsp; Connection Analysis &nbsp;•&nbsp;
  OCR Extraction &nbsp;•&nbsp; 3-Line Generation &nbsp;•&nbsp; Standards Compliance
</p>
<hr>
""", unsafe_allow_html=True)

# ── Standards Text Box (always visible, like the mechanical POC) ──────────────
st.markdown("## 📐 Design Procedure & Standards Guidelines")
st.markdown(
    "_Paste your design procedure, IEC / NFPA / company standards here. "
    "These will be used in Step 5 to evaluate the diagram against the guidelines._"
)
user_standards = st.text_area(
    "Standards / Guidelines Text",
    placeholder="""Example:
IEC 60617 — All symbols must follow IEC standard representations.
IEC 60947-2 — MCCBs must be rated for prospective short-circuit current.
IEC 60947-4 — Every motor must have: MCCB + Contactor + Overload relay.
IEC 61439 — Switchgear must be rated for system voltage and fault level.
NFPA 79 — Control circuits must be separately protected.
Design Rule — Upstream breaker rating must exceed downstream breaker rating.
Design Rule — Transformer secondary must have ACB or MCCB protection.""",
    height=160,
    label_visibility="visible",
)

st.markdown("---")

# ── Upload display area ───────────────────────────────────────────────────────
if uploaded:
    st.markdown(f"**📄 {uploaded.name}** &nbsp; `{uploaded.size/1024:.1f} KB`",
                unsafe_allow_html=True)

st.markdown("---")

# ═════════════════════════════════════════════════════════════════════════════
# PROCESSING PIPELINE
# ═════════════════════════════════════════════════════════════════════════════

if process_btn and uploaded:
    image_bytes = uploaded.read()
    st.session_state["original_bytes"] = image_bytes

    with st.status("🔄 Running Panel2Wire Analysis Pipeline...", expanded=True) as status:

        # Step 1: Symbol Detection
        st.write("🔍 Step 1: Detecting electrical symbols...")
        detector = ElectricalSymbolDetector(confidence_threshold=conf_thresh)
        det_result = detector.detect(image_bytes)

        detections = det_result.get("detections", [])
        # Apply type filter
        if filter_type != "All":
            detections = [d for d in detections if d.get("type") == filter_type]

        st.session_state["detections"]    = detections
        st.session_state["annotated_img"] = det_result.get("annotated_image")
        st.write(f"   ✅ Detected {len(detections)} symbols")

        # Step 2: OCR Extraction
        st.write("📝 Step 2: Extracting text & annotations (OCR)...")
        ocr_engine = ElectricalOCR()
        ocr_result = ocr_engine.extract(image_bytes)
        st.session_state["ocr_result"] = ocr_result
        st.write(f"   ✅ Extracted {ocr_result.get('total_text_items', 0)} text items")

        # Step 3: Connection Analysis
        st.write("🔗 Step 3: Analyzing electrical connections...")
        h, w = det_result["original_image"].shape[:2]
        analyzer = ConnectionAnalyzer(detections, (h, w))
        connections = analyzer.analyze_connections()
        st.session_state["connections"] = connections
        st.write(f"   ✅ Identified {len(connections)} connections")

        # Step 4: Generate Diagrams
        st.write("📐 Step 4: Generating Three-Line, Control & Panel diagrams...")
        st.session_state["three_line_img"] = analyzer.generate_three_line_image()
        st.session_state["control_img"]    = analyzer.generate_control_diagram_image()
        st.session_state["panel_img"]      = analyzer.generate_panel_wiring_image()
        st.write("   ✅ Diagrams generated")

        # Step 5: Standards Evaluation
        st.write("📋 Step 5: Evaluating against IEC/NFPA standards...")
        evaluator = StandardsEvaluator()
        std_result = evaluator.evaluate(detections, connections, user_standards)
        st.session_state["standards_result"] = std_result
        st.write(f"   ✅ Standards check: {std_result.get('overall_status','—')} "
                 f"(Score: {std_result.get('compliance_score',0)}/100)")

        st.session_state["processed"] = True
        status.update(label="✅ Analysis Complete!", state="complete")

# ═════════════════════════════════════════════════════════════════════════════
# RESULTS TABS  (exactly matching the mechanical POC tab layout)
# ═════════════════════════════════════════════════════════════════════════════

if st.session_state.get("processed") and st.session_state.get("detections") is not None:

    detections   = st.session_state["detections"]
    connections  = st.session_state["connections"] or []
    ocr_result   = st.session_state["ocr_result"]  or {}
    std_result   = st.session_state["standards_result"] or {}
    orig_bytes   = st.session_state["original_bytes"]

    # Load original PIL image
    orig_pil = Image.open(io.BytesIO(orig_bytes))

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🔍 Symbol Detection",
        "📝 OCR Extraction",
        "🔗 Connection Analysis",
        "📊 Summary Dashboard",
        "📋 Standards Evaluation",
    ])

    # ═══════════════════════════════════════════════════════════════════════
    # TAB 1 — Symbol Detection  (like the mechanical POC view detection tab)
    # ═══════════════════════════════════════════════════════════════════════
    with tab1:
        st.markdown('<p class="step-header">Step 1: Symbol Detection</p>', unsafe_allow_html=True)

        # Two-column layout: Original | Detected  (exact POC layout)
        col_orig, col_det = st.columns(2)

        with col_orig:
            st.markdown("#### 📄 Original Electrical Diagram")
            st.image(orig_pil, use_container_width=True)
            # Caption from OCR title info
            title_info = ocr_result.get("title_info", {})
            caption = title_info.get("project", "Uploaded Electrical Diagram")
            st.caption(caption)

        with col_det:
            st.markdown("#### 🔍 Detected Symbols")
            ann = st.session_state.get("annotated_img")
            if ann is not None:
                st.image(np_to_pil(ann), use_container_width=True)
            st.caption(f"Total Symbols Detected: **{len(detections)}**")

        # Total count metric (matches POC "Total Views Detected: 8")
        st.markdown(f"**Total Symbols Detected**")
        st.markdown(f"<h1 style='margin:0;color:#1E3A5F'>{len(detections)}</h1>",
                    unsafe_allow_html=True)

        st.markdown("---")

        # ── Detection Table (matches POC symbol table) ────────────────────
        st.markdown("#### 🗂️ Detected Symbols List")

        col_id, col_sym, col_tag, col_type, col_phase, col_volt, col_rat, col_conf, col_desc = st.columns(
            [0.5, 1.2, 1.0, 1.2, 0.8, 0.9, 0.9, 0.8, 2.5]
        )
        for label, col in zip(
            ["ID","Symbol","Tag","Type","Phase","Voltage","Rating","Conf","Description"],
            [col_id,col_sym,col_tag,col_type,col_phase,col_volt,col_rat,col_conf,col_desc],
        ):
            col.markdown(f"**{label}**")

        st.markdown("<hr style='margin:4px 0'>", unsafe_allow_html=True)

        for d in detections:
            col_id, col_sym, col_tag, col_type, col_phase, col_volt, col_rat, col_conf, col_desc = st.columns(
                [0.5, 1.2, 1.0, 1.2, 0.8, 0.9, 0.9, 0.8, 2.5]
            )
            col_id.write(d.get("id",""))
            col_sym.write(f"`{d.get('symbol','')}`")
            col_tag.write(d.get("tag",""))
            col_type.write(d.get("type",""))
            col_phase.write(d.get("phase",""))
            col_volt.write(d.get("voltage",""))
            col_rat.write(d.get("rating",""))
            conf = d.get("confidence", 0)
            col_conf.write(f"{confidence_color(conf)} {conf:.2f}")
            col_desc.write(d.get("description","")[:60])

        # Recognition Confidence sidebar card
        st.markdown("---")
        st.markdown("#### 🎯 Recognition Confidence")
        conf_cols = st.columns(min(len(detections), 4))
        for i, d in enumerate(detections[:8]):
            conf = d.get("confidence", 0)
            conf_cols[i % 4].metric(
                label=d.get("tag",""),
                value=f"{conf:.2f}",
                delta=d.get("symbol",""),
            )

        # Detection complete summary
        stats = {}
        for d in detections:
            t = d.get("type","Unknown")
            stats[t] = stats.get(t, 0) + 1

        st.success(f"✅ Detection Completed  |  Total Symbols: **{len(detections)}**  |  "
                   f"Total Connections: **{len(connections)}**")

    # ═══════════════════════════════════════════════════════════════════════
    # TAB 2 — OCR Extraction
    # ═══════════════════════════════════════════════════════════════════════
    with tab2:
        st.markdown('<p class="step-header">Step 2: OCR Text Extraction</p>', unsafe_allow_html=True)
        st.caption("Extracts component tags, voltage ratings, wire numbers and terminal labels from the diagram.")

        ocr_ann = ocr_result.get("annotated_image")

        col_seg, col_ocr = st.columns(2)

        with col_seg:
            st.markdown("#### 📄 Original Diagram")
            st.image(orig_pil, use_container_width=True)
            st.caption("Uploaded electrical diagram")

        with col_ocr:
            st.markdown("#### 📝 OCR Annotated Output")
            if ocr_ann is not None:
                st.image(np_to_pil(ocr_ann), use_container_width=True)
            st.caption("Text regions highlighted")

        st.markdown("---")

        # OCR results table (matches POC "OCR — Dimension Values" table)
        st.markdown("#### 📋 OCR — Extracted Text Values (per region):")

        text_regions = ocr_result.get("text_regions", [])
        if text_regions:
            cols = st.columns([0.5, 2.5, 1.5, 1.2, 1.5])
            for label in ["#","Text","Category","X pos","Y pos"]:
                cols[["#","Text","Category","X pos","Y pos"].index(label)].markdown(f"**{label}**")
            st.markdown("<hr style='margin:4px 0'>", unsafe_allow_html=True)

            for i, region in enumerate(text_regions[:25]):
                cols = st.columns([0.5, 2.5, 1.5, 1.2, 1.5])
                cols[0].write(i)
                cols[1].write(region.get("text",""))
                cols[2].write(region.get("category",""))
                cols[3].write(f"{region.get('x_frac',0):.3f}")
                cols[4].write(f"{region.get('y_frac',0):.3f}")
        else:
            st.info("No text regions extracted.")

        st.markdown("---")
        st.markdown("#### 📊 Full OCR Summary")

        title_info = ocr_result.get("title_info", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Project", title_info.get("project","—")[:20])
        c2.metric("System Voltage", title_info.get("voltage","—"))
        c3.metric("Frequency", title_info.get("frequency","—"))
        c4.metric("Standard", title_info.get("standard","—")[:15])

        all_text = ocr_result.get("all_text", [])
        if all_text:
            st.markdown("**All Extracted Text:**")
            st.code("  |  ".join(all_text[:40]))

        tags = ocr_result.get("component_tags", [])
        volts = ocr_result.get("voltage_ratings", [])
        if tags or volts:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Component Tags Extracted:**")
                for t in tags[:10]:
                    st.write(f"• `{t.get('tag','')}` — {t.get('type_hint','')}")
            with c2:
                st.markdown("**Voltage Ratings Extracted:**")
                for v in volts[:10]:
                    st.write(f"• `{v.get('value','')}`")

    # ═══════════════════════════════════════════════════════════════════════
    # TAB 3 — Connection Analysis  (three-line, control, panel diagrams)
    # ═══════════════════════════════════════════════════════════════════════
    with tab3:
        st.markdown('<p class="step-header">Step 3: Connection Analysis & Diagram Generation</p>',
                    unsafe_allow_html=True)

        # Connection graph
        st.markdown("#### 🔗 Detected Electrical Connections")
        if connections:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Connection Table**")
                for i, conn in enumerate(connections[:15]):
                    st.markdown(
                        f"`{conn.get('wire_id','')}` &nbsp; "
                        f"**{conn.get('from_tag','')}** `{conn.get('from_terminal','')}` → "
                        f"**{conn.get('to_tag','')}** `{conn.get('to_terminal','')}` "
                        f"— _{conn.get('wire_type','')}_ {conn.get('phase','')}",
                        unsafe_allow_html=True,
                    )
            with c2:
                st.markdown("**Connection Hierarchy**")
                # Build tree view
                parents = set(c.get("from_tag","") for c in connections)
                children = set(c.get("to_tag","") for c in connections)
                roots = parents - children
                for root in list(roots)[:6]:
                    st.markdown(f"🔵 **{root}**")
                    for conn in connections:
                        if conn.get("from_tag") == root:
                            st.markdown(f"&nbsp;&nbsp;&nbsp;&nbsp;└─ {conn.get('to_tag','')}")
        else:
            st.info("No connections identified.")

        st.markdown("---")

        # Generated diagrams — 3 columns (matches POC output section)
        st.markdown("#### ⚡ Generated Electrical Diagrams")
        d_col1, d_col2, d_col3 = st.columns(3)

        with d_col1:
            st.markdown("**Three-Line Diagram**")
            tl = st.session_state.get("three_line_img")
            if tl is not None:
                st.image(np_to_pil(tl), use_container_width=True)
                st.download_button(
                    "⬇ Download PNG",
                    data=pil_bytes(np_to_pil(tl)),
                    file_name="Panel2Wire_3Line.png",
                    mime="image/png",
                )

        with d_col2:
            st.markdown("**Control Diagram**")
            ctrl = st.session_state.get("control_img")
            if ctrl is not None:
                st.image(np_to_pil(ctrl), use_container_width=True)
                st.download_button(
                    "⬇ Download PNG",
                    data=pil_bytes(np_to_pil(ctrl)),
                    file_name="Panel2Wire_Control.png",
                    mime="image/png",
                )

        with d_col3:
            st.markdown("**Panel Wiring Diagram**")
            pnl = st.session_state.get("panel_img")
            if pnl is not None:
                st.image(np_to_pil(pnl), use_container_width=True)
                st.download_button(
                    "⬇ Download PNG",
                    data=pil_bytes(np_to_pil(pnl)),
                    file_name="Panel2Wire_Panel.png",
                    mime="image/png",
                )

    # ═══════════════════════════════════════════════════════════════════════
    # TAB 4 — Summary Dashboard
    # ═══════════════════════════════════════════════════════════════════════
    with tab4:
        st.markdown('<p class="step-header">Step 4: Summary Dashboard</p>', unsafe_allow_html=True)

        # ── Top metrics ───────────────────────────────────────────────────
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Total Symbols",    len(detections))
        m2.metric("Total Connections", len(connections))
        avg_conf = (sum(d["confidence"] for d in detections)/len(detections)) if detections else 0
        m3.metric("Avg Confidence",   f"{avg_conf:.2f}")
        m4.metric("OCR Text Items",   ocr_result.get("total_text_items",0))
        m5.metric("Compliance Score", f"{std_result.get('compliance_score',0)}/100")

        st.markdown("---")

        # ── Symbol type breakdown ─────────────────────────────────────────
        st.markdown("#### 🔌 Symbol Type Breakdown")
        type_counts = {}
        for d in detections:
            t = d.get("type","Unknown")
            type_counts[t] = type_counts.get(t, 0) + 1

        if type_counts:
            bar_cols = st.columns(len(type_counts))
            for i, (t, count) in enumerate(sorted(type_counts.items(), key=lambda x:-x[1])):
                bar_cols[i].metric(t, count)

        st.markdown("---")

        # ── Detection Details Table (exact match to mechanical POC) ───────
        st.markdown("#### 🗂️ Detection Details Table")

        col_headers = ["ID","Symbol / Text","Type","Confidence","IEC Standard","Description / Value"]
        header_cols = st.columns([0.5, 1.5, 1.3, 1.0, 1.5, 2.5])
        for label, col in zip(col_headers, header_cols):
            col.markdown(f"**{label}**")
        st.markdown("<hr style='margin:4px 0'>", unsafe_allow_html=True)

        for d in detections:
            row_cols = st.columns([0.5, 1.5, 1.3, 1.0, 1.5, 2.5])
            conf = d.get("confidence", 0)
            row_cols[0].write(d.get("id",""))
            row_cols[1].write(f"`{d.get('tag','')}` — {d.get('symbol','')}")
            row_cols[2].write(d.get("type",""))
            row_cols[3].markdown(f"{confidence_color(conf)} **{conf:.2f}**")
            row_cols[4].write(d.get("iec",""))
            row_cols[5].write(d.get("description","")[:60])

        st.markdown("---")

        # ── Output Files Export Section ───────────────────────────────────
        st.markdown("#### 💾 Export & Download Output Files")

        gen = ReportGenerator(
            detections,
            connections,
            project_name=uploaded.name.replace(".","_") if uploaded else "Panel2Wire",
        )

        export_cols = st.columns(5)
        with export_cols[0]:
            bom = gen.generate_bom_excel()
            if bom:
                st.download_button(
                    "📊 Bill of Materials\n(.xlsx)",
                    data=bom,
                    file_name="Panel2Wire_BOM.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )
                st.success("components_bom.xlsx ✓")

        with export_cols[1]:
            wl = gen.generate_wire_list_excel()
            if wl:
                st.download_button(
                    "🔗 Wire List\n(.xlsx)",
                    data=wl,
                    file_name="Panel2Wire_WireList.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )
                st.success("wire_list.xlsx ✓")

        with export_cols[2]:
            tr = gen.generate_terminal_excel()
            if tr:
                st.download_button(
                    "🔌 Terminal Report\n(.xlsx)",
                    data=tr,
                    file_name="Panel2Wire_Terminals.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )
                st.success("terminal_report.xlsx ✓")

        with export_cols[3]:
            dim = gen.generate_dimensions_excel()
            if dim:
                st.download_button(
                    "📐 Dimensions/GD&T\n(.xlsx)",
                    data=dim,
                    file_name="Panel2Wire_Dimensions.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )
                st.success("dimensions.xlsx ✓")

        with export_cols[4]:
            pdf = gen.generate_pdf_report()
            if pdf:
                st.download_button(
                    "📄 Full PDF Report\n(.pdf)",
                    data=pdf,
                    file_name="Panel2Wire_Report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
                st.success("project_report.pdf ✓")

        # Annotated diagram download
        st.markdown("---")
        st.markdown("#### 🖼️ Download Annotated Diagram")
        ann_img = st.session_state.get("annotated_img")
        if ann_img is not None:
            ann_pil = np_to_pil(ann_img)
            dcols = st.columns(4)
            dcols[0].download_button(
                "📷 Annotated PNG",
                data=pil_bytes(ann_pil),
                file_name="Panel2Wire_Annotated.png",
                mime="image/png",
                use_container_width=True,
            )

    # ═══════════════════════════════════════════════════════════════════════
    # TAB 5 — Standards Evaluation  (matches POC "Standards Evaluation" tab)
    # ═══════════════════════════════════════════════════════════════════════
    with tab5:
        st.markdown('<p class="step-header">Step 5: Standards & Compliance Evaluation</p>',
                    unsafe_allow_html=True)

        # Overall status banner
        status_val = std_result.get("overall_status","—")
        score      = std_result.get("compliance_score", 0)

        if status_val == "PASS":
            st.success(f"✅ Overall Status: **PASS**  |  Compliance Score: **{score}/100**")
        elif status_val == "PASS_WITH_WARNINGS":
            st.warning(f"⚠️ Overall Status: **PASS WITH WARNINGS**  |  Score: **{score}/100**")
        else:
            st.error(f"❌ Overall Status: **FAIL**  |  Score: **{score}/100**")

        st.info(f"**Summary:** {std_result.get('summary','—')}")

        st.markdown("---")

        # ── Compliance Checks Table ───────────────────────────────────────
        st.markdown("#### 📋 Compliance Checks")
        checks = std_result.get("checks", [])
        if checks:
            for check in checks:
                chk_status = check.get("status","—")
                icon = "✅" if chk_status=="PASS" else ("⚠️" if chk_status=="WARNING" else "❌")
                with st.expander(f"{icon} **{check.get('rule','')}** — {check.get('finding','')}"):
                    st.markdown(f"**Status:** {chk_status}")
                    st.markdown(f"**Finding:** {check.get('detail','')}")
                    if check.get("recommendation"):
                        st.markdown(f"**Recommendation:** {check.get('recommendation','')}")

        st.markdown("---")
        col_a, col_b = st.columns(2)

        with col_a:
            # Critical issues
            critical = std_result.get("critical_issues", [])
            if critical:
                st.markdown("#### 🔴 Critical Issues")
                for issue in critical:
                    st.error(f"• {issue}")

            # Warnings
            warnings = std_result.get("warnings", [])
            if warnings:
                st.markdown("#### ⚠️ Warnings")
                for w in warnings:
                    st.warning(f"• {w}")

        with col_b:
            # Passed checks
            passed = std_result.get("passed_checks", [])
            if passed:
                st.markdown("#### ✅ Passed Checks")
                for p in passed:
                    st.success(f"• {p}")

        # Design Recommendations
        recs = std_result.get("design_recommendations", [])
        if recs:
            st.markdown("---")
            st.markdown("#### 💡 Design Recommendations")
            for r in recs:
                st.info(f"• {r}")

        # Applied Standards
        if user_standards.strip():
            st.markdown("---")
            st.markdown("#### 📖 Applied Standards (User-Defined)")
            st.code(user_standards, language=None)

# ═════════════════════════════════════════════════════════════════════════════
# INITIAL STATE — before any upload (matches POC initial screen)
# ═════════════════════════════════════════════════════════════════════════════

elif not st.session_state.get("processed"):
    st.markdown("### 📤 Upload Electrical SLD / Schematic")
    st.markdown(
        "Use the **sidebar** to upload your electrical diagram (JPG, PNG) "
        "and click **Analyze Electrical Diagram** to start the AI pipeline."
    )

    # Example diagram types
    st.markdown("---")
    st.markdown("#### ✅ Supported Diagram Types")
    ec1, ec2, ec3 = st.columns(3)
    with ec1:
        st.markdown("""
**Power Distribution**
- 33kV / 11kV incoming
- Transformers (VCB, CT, ACB)
- Bus sections
- Feeder circuits
""")
    with ec2:
        st.markdown("""
**Motor Control**
- DOL starters
- Star-Delta starters
- VFD panels
- Contactor + OL circuits
""")
    with ec3:
        st.markdown("""
**Control Panels**
- PLC panels
- Relay control circuits
- MCC layouts
- Terminal strip diagrams
""")

    # Pipeline overview (matches POC pipeline description)
    st.markdown("---")
    st.markdown("#### 🔄 Analysis Pipeline")
    p1, p2, p3, p4, p5 = st.columns(5)
    for col, (num, label, icon) in zip([p1,p2,p3,p4,p5], [
        ("1","Symbol\nDetection","🔍"),
        ("2","OCR Text\nExtraction","📝"),
        ("3","Connection\nAnalysis","🔗"),
        ("4","Summary\nDashboard","📊"),
        ("5","Standards\nEvaluation","📋"),
    ]):
        col.markdown(
            f"<div style='text-align:center;background:#f0f4ff;border-radius:8px;padding:12px'>"
            f"<div style='font-size:1.8rem'>{icon}</div>"
            f"<div style='font-weight:700;color:#1E3A5F'>Step {num}</div>"
            f"<div style='font-size:0.8rem;color:#555'>{label}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
