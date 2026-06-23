# VIGIL – Traffic Enforcement Planning System

**Flipkart Gridlock 2.0 Challenge Submission**

🚀 **[Live Demo](https://vigil-traffic-enforcement-planning.streamlit.app/)** | 📖 [Documentation](#documentation) | 🐛 [Report Issues](https://github.com/ADITYASINGH0175/VIGIL-Traffic-enforcement-planning/issues)

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.58.0%2B-red)](https://streamlit.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-3.3%2B-brightgreen)](https://lightgbm.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## What is VIGIL?

VIGIL is an AI-powered decision support system for optimizing traffic enforcement operations. It uses machine learning to predict high-risk junctions in Bengaluru and intelligently allocates limited tow truck resources to maximize enforcement impact.

**Key capabilities:**
- **Violation prediction** via LightGBM models trained on anonymized police data
- **Risk scoring** using the ChokePoint Index (CPI)—a composite metric combining violation volume, vehicle weight, spatial patterns, and temporal factors
- **Fleet optimization** through intelligent truck-type assignment (heavy vs. light) matching junction risk profiles

---

## Recent Updates

**Version 1.58.0+ Compatibility** (June 2026)
- ✅ Updated to Streamlit 1.58.0+ with latest API compatibility
- ✅ Replaced deprecated `st.components.v1.html` with `st.html()`
- ✅ Updated `use_container_width=True` → `width='stretch'` for all chart renderings
- ✅ Updated Plotly maps from `Scattermapbox` to `Scattermap` API
- ✅ All deprecation warnings resolved

---

## Why VIGIL?

**For Traffic Police:**
- ⚡ **Real-time optimization** – Allocate resources to highest-impact junctions instantly
- 🎯 **Data-driven decisions** – Replace guesswork with ML-backed predictions
- 📊 **Shift planning** – Plan enforcement for any date, time, and available resources
- 🚚 **Smart dispatch** – Match tow truck capacity (heavy/light) to junction needs

**For cities:**
- Reduce violations while managing limited enforcement budgets
- Improve traffic safety through targeted enforcement
- Understand violation patterns across time and location

---

## Quick Start

### Prerequisites
- **Python 3.9** or higher
- **pip** (Python package manager)
- **Git** (for cloning the repository)

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/ADITYASINGH0175/VIGIL-Traffic-enforcement-planning.git
   cd VIGIL-Traffic-enforcement-planning
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   # Using venv (built-in)
   python -m venv venv
   
   # Activate on Windows
   venv\Scripts\activate
   
   # Or on macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Running the App Locally

```bash
streamlit run vigil/app.py
```

The app opens at `http://localhost:8501` in your browser.

#### Running on a custom port:
```bash
streamlit run vigil/app.py --server.port 8080
```

### Quick Example

1. Select a **date and hour** for planning (e.g., Monday 9 AM)
2. Enter **available resources**: 10 officers, 3 heavy tows, 6 light tows
3. Choose **filters**: specific police stations, real junctions only
4. View **real-time results**: Top 10 junctions ranked by risk with optimal truck assignments

---

## Project Structure

```
vigil/                          # Main application package
├── __init__.py                # Package metadata and exports
├── app.py                     # Streamlit frontend UI
├── cpi.py                     # ChokePoint Index (risk scoring)
└── dispatch.py                # Fleet optimizer (truck assignment)

artifacts/                      # Pre-trained models and lookup data
├── model.txt                  # LightGBM trained model
├── feature_lookup.parquet     # Pre-computed junction features
├── locations.parquet          # Junction coordinates
├── meta.json                  # Model training metadata
└── metrics.json               # Model performance metrics

data/                           # Raw data (git-ignored)
└── jan to may police violation_anonymized.csv

notebooks/                      # Exploratory analysis
└── Untitled.ipynb             # Development & testing notebook

setup.py                        # Python package configuration
requirements.txt                # Dependency list
.gitignore                      # Git exclusions
README.md                       # This file
```

---

## How It Works

### Three-Step Pipeline

#### 1️⃣ **Prediction** – `vigil/app.py`
- Loads pre-trained LightGBM model
- Extracts temporal features (day-of-week, hour, cycles)
- Predicts violation count per junction for the selected time window

#### 2️⃣ **Scoring** – `vigil/cpi.py`
Computes the **ChokePoint Index (CPI)** combining:

| Factor | Formula | Impact |
|--------|---------|--------|
| **Base Impact** | `violations × vehicle_weight + heavy_bonus` | Volume & vehicle mass |
| **Spatial** | `1.0 + junction_bonus + choke_ratio` | Real location, crossing patterns |
| **Temporal** | `1.0 + peak_boost - night_suppression` | Time-of-day effects |

**Threat Tiers** (color-coded):
- 🔴 **Critical**: CPI ≥ 67
- 🟠 **Elevated**: 33–66
- 🟢 **Low**: < 33

#### 3️⃣ **Dispatch** – `vigil/dispatch.py`
Greedy algorithm allocates trucks:
1. Rank junctions by CPI (highest risk first)
2. For each junction, assign truck type:
   - **Heavy Tow** if `avg_weight ≥ 3.5` or (`weight ≥ 2.5` AND `choke > 0.3`)
   - **Light Tow** otherwise
3. Substitute only if primary type exhausted

---

## Key Features

### 📅 Interactive Planning
- Date/time picker for any shift (past or future)
- Resource sliders for officers and trucks

### 🔍 Flexible Filtering
- Filter by police station(s)
- Toggle "real junctions only"
- Set risk thresholds (show all, Elevated+, or Critical only)

### 📊 Real-Time Dashboard
- KPI strip: total violations, enforcement scope, vehicle distribution
- Junction board: CPI scores, threat tiers, dominant vehicle types
- Truck assignments: matched/substitute status per junction

### 🎨 Dark UI
- Production-ready Streamlit theming
- Responsive design for desktop & tablet
- Accessible color coding for threat levels

---

## Model Details

**Algorithm:** LightGBM (Gradient Boosted Trees)

**Training Data:**
- ~15,000+ anonymized police violation records
- Jan–May (seasonal coverage)
- Features: temporal cycles, junction characteristics, vehicle composition

**Features Used:**
```python
PEAK_HOURS = [7, 8, 9, 17, 18, 19, 20]      # Morning & evening rush
NIGHT_HOURS = [22, 23, 0, 1, 2, 3, 4, 5]    # Low civilian exposure
HEAVY_FOOTPRINT_THRESHOLD = 3.5              # Vehicle weight cutoff
```

**Output:** Predicted violation count per junction per hour

---

## Configuration

Adjust operational constants in the code:

**Time windows** (`vigil/cpi.py`):
```python
PEAK_HOURS = [7, 8, 9, 17, 18, 19, 20]
NIGHT_HOURS = [22, 23, 0, 1, 2, 3, 4, 5]
```

**Truck allocation** (`vigil/dispatch.py`):
```python
HEAVY_FOOTPRINT_THRESHOLD = 3.5  # Avg vehicle weight (kg)
```

---

## Troubleshooting

### Common Issues & Solutions

#### ❌ "Could not open artifacts/model.txt"
**Cause:** Pre-trained model file is missing or not in the correct location.

**Solution:**
- Ensure `artifacts/` directory exists with all required files:
  - `model.txt` (LightGBM model)
  - `feature_lookup.parquet` (junction features)
  - `locations.parquet` (coordinates)
  - `meta.json` (metadata)
  - `metrics.json` (metrics)
- Check file paths are relative to the root directory

#### ❌ "No coordinates available" in map view
**Cause:** Location data (`locations.parquet`) is missing or improperly formatted.

**Solution:**
- Regenerate or obtain `locations.parquet` with columns: `police_station`, `junction_name`, `lat`, `lon`
- Ensure junction names match exactly with feature lookup data

#### ❌ "ModuleNotFoundError: No module named 'streamlit'"
**Cause:** Dependencies not installed or virtual environment not activated.

**Solution:**
```bash
# Activate your virtual environment first
venv\Scripts\activate  # Windows
source venv/bin/activate  # macOS/Linux

# Then install dependencies
pip install -r requirements.txt
```

#### ❌ Streamlit deprecation warnings in logs
**Cause:** Using older Streamlit version (< 1.58.0).

**Solution:**
```bash
pip install --upgrade streamlit
```

#### ❌ App is slow or unresponsive
**Cause:** Large dataset or slow file I/O on first load.

**Solution:**
- Streamlit caches results with `@st.cache_resource` and `@st.cache_data`
- First load takes 5-10 seconds, subsequent loads are instant
- Try refreshing the browser or restarting Streamlit

### Reporting Issues

If you encounter a problem:
1. Check the [Issues](https://github.com/ADITYASINGH0175/VIGIL-Traffic-enforcement-planning/issues) page
2. Enable debug mode: `streamlit run vigil/app.py --logger.level=debug`
3. Include error messages, OS, Python version, and reproduction steps

✅ **Anonymized data:** No personal identifiers in raw records or model features  
✅ **Aggregated metrics:** All outputs are junction-level summaries, not individual violations  
✅ **Fair allocation:** Algorithm is deterministic and explainable

---

## Deployment

### Deploy to Streamlit Cloud

1. **Push code to GitHub**
2. **Sign in** at [share.streamlit.io](https://share.streamlit.io)
3. **Click "New app"** and select your repository, branch, and `vigil/app.py`
4. **Configure secrets** (if needed) in Settings
5. **Deploy!**

**Important:** Ensure all artifact files are committed to Git or stored in a publicly accessible location.

### Deploy to Other Platforms

#### Docker
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
CMD ["streamlit", "run", "vigil/app.py"]
```

#### AWS/GCP/Azure
- Package as Docker container or Python app
- Ensure artifact files are accessible (cloud storage or embedded)
- Configure environment variables as needed

---

## Local Development

Clone and install in editable mode:
```bash
pip install -e .
```

### Code Structure
- **`vigil/app.py`** – Main Streamlit interface (UI, layout, data flow)
- **`vigil/cpi.py`** – ChokePoint Index calculation and threat tier assignment
- **`vigil/dispatch.py`** – Fleet optimization algorithm
- **`vigil/__init__.py`** – Package exports and metadata

### Making Changes

1. Edit code in `vigil/` directory
2. Streamlit auto-reloads on file save (see terminal for changes)
3. Test locally: `streamlit run vigil/app.py`
4. Commit and push to GitHub

### Code Documentation
View docstrings for key functions:
```python
from vigil.cpi import compute_cpi
help(compute_cpi)

from vigil.dispatch import assign_fleet
help(assign_fleet)
```

---

## Getting Help

### Documentation
- Embedded docstrings in all modules
- Detailed comments in complex logic
- This README for architecture and configuration

### Issues & Questions
- Open an [issue](https://github.com/ADITYASINGH0175/VIGIL-Traffic-enforcement-planning/issues) on GitHub
- Check [Troubleshooting](#troubleshooting) section first
- Include error logs, OS, Python version in bug reports

---

## Contributing

We welcome contributions! Please:

1. **Fork** the repository
2. **Create a feature branch:** `git checkout -b feature/your-feature`
3. **Commit changes:** `git commit -m "Add your feature"`
4. **Push:** `git push origin feature/your-feature`
5. **Open a Pull Request** with a clear description

For substantial changes, please open an issue first to discuss your idea.

---

## Maintainers

- **Aditya Singh** ([@ADITYASINGH0175](https://github.com/ADITYASINGH0175)) – Creator & Lead Developer

---

## License

This project is licensed under the MIT License – see [LICENSE](LICENSE) for details.

---

## Acknowledgments

Built for Bengaluru Traffic Police to help optimize enforcement operations using data and machine learning.

---

**Questions or feedback?** Reach out via [GitHub Issues](https://github.com/ADITYASINGH0175/VIGIL-Traffic-enforcement-planning/issues).


