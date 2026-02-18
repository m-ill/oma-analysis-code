# Non-Stationary Typhoon Response Analysis Code

This repository contains the Python implementation for the manuscript:
**"Robust Operational Modal Analysis for Non-Stationary Typhoon Response using Physics-Guided AI Denoising"**

## Project Structure

- `src/`: Source code for analysis, AI model, and figure generation.
- `data/`: Data directory.
  - `raw/`: Place your raw measurement data here (`ambient`, `chaba`, `danas`).
  - `01_metadata/`: Contains `inventory_txt.csv`.
- `results/`: Output directory for figures, models, and experiment logs.
  - `models/`: Pre-trained AI models (`denoiser_*.pt`).
  - `experiments/`: Experiment results (`experiment_results.csv`).

## Installation

1. Install Python 3.8 or higher.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Data Setup

1. Create the following directories inside `data/raw/`:
   - `data/raw/ambient`
   - `data/raw/chaba`
   - `data/raw/danas`
2. Place the corresponding `.txt` acceleration data files into these folders.
   - The file naming convention should match accessing logic in `src/common.py` (e.g., `AccData_DD-Mon-YYYY_HHhMMmSSs.txt`).

## Usage

### 1. Regenerate Manuscript Figures
To regenerate all figures (Fig 1–10) using the provided pre-trained models and experiment results:
```bash
python src/regenerate_figures.py
```
Outputs will be saved in `results/`.

### 2. Run Experiments (Validation)
To run the full validation pipeline (Raw vs. Proposed vs. Reference):
```bash
python src/experiment_runner.py
```

### 3. Train AI Denoiser
To retrain the physics-guided denoising model:
```bash
python src/train_denoiser.py
```

## License
MIT License
