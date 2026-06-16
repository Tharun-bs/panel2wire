# Panel2Wire — AI-Based Electrical SLD Analyzer (Streamlit)

> Upload any electrical Single Line Diagram → AI detects symbols, extracts text, traces connections, generates Three-Line diagrams, and evaluates against IEC/NFPA standards.

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
streamlit run app.py
```

Opens at **http://localhost:8501**

---

## 🖥️ UI Layout (matches mechanical POC exactly)

```
┌─────────────────────────────────────────────────────────────────┐
│  LEFT SIDEBAR                    │  MAIN WORKSPACE              │
│  ─────────────────               │  ───────────────────          │
│  Upload Electrical Diagram       │  ⚡ Panel2Wire Header         │
│  Confidence Threshold Slider     │                               │
│  Filter Symbol Type              │  Standards Guidelines Box     │
│  ⚡ Analyze Button               │                               │
│  Instructions / Tips             │  TABS:                        │
│                                  │  1. 🔍 Symbol Detection       │
│                                  │  2. 📝 OCR Extraction         │
│                                  │  3. 🔗 Connection Analysis    │
│                                  │  4. 📊 Summary Dashboard      │
│                                  │  5. 📋 Standards Evaluation   │
└─────────────────────────────────────────────────────────────────┘
```

---

## ⚡ Analysis Pipeline (5 Steps)

| Step | Module | What it does |
|------|--------|-------------|
| 1 | Symbol Detection | Claude Vision API identifies VCB, MCCB, Motor, Relay etc. |
| 2 | OCR Extraction | Extracts tags, ratings, wire numbers, terminal labels |
| 3 | Connection Analysis | Claude API traces electrical connections + generates 3-line/control/panel diagrams |
| 4 | Summary Dashboard | Metrics, detection table, download all reports |
| 5 | Standards Evaluation | Claude checks against IEC 60617 / 60947 / NFPA 79 |

---

## 📤 Input Formats

| Format | Description |
|--------|-------------|
| JPG/JPEG | Photograph of SLD or schematic |
| PNG | Scanned or exported diagram image |

**Best results with:** Clear, high-contrast SLD images at 1000px+ resolution.

---

## 📥 Output Files (all downloadable)

| File | Format | Contents |
|------|--------|----------|
| Annotated Diagram | PNG | Original + detected symbol bounding boxes |
| Bill of Materials | Excel | Component list with IEC standard references |
| Wire List | Excel | Complete wire schedule |
| Terminal Report | Excel | Terminal allocation per device |
| Dimensions/GD&T | Excel | Device dimensions with IEC tolerances |
| Full Report | PDF | Combined project summary |

---

## 🔧 Technologies

| Layer | Technology |
|-------|-----------|
| UI | Streamlit |
| AI Vision | Claude claude-sonnet-4-20250514 (Anthropic) |
| Image Processing | OpenCV |
| Reports | openpyxl + reportlab |
| CAD | ezdxf |

---

## 📋 IEC Standards Used

- **IEC 60617** — Electrical symbols
- **IEC 60947** — Low-voltage switchgear
- **IEC 61439** — Switchgear assemblies
- **IEC 60076** — Transformers
- **IEC 61869** — Instrument transformers
- **IEC 60034** — Rotating machines
- **NFPA 79** — Industrial machinery electrical standard

---

## 🆘 Troubleshooting

**Streamlit not found:**
```bash
pip install streamlit
```

**Claude API error:**
- Ensure `ANTHROPIC_API_KEY` is set, OR
- The app uses the default Anthropic client which reads from environment automatically

**OpenCV error:**
```bash
pip install opencv-python-headless
```
