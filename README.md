# Speech DSP & Acoustic Modeling (FBANK, MFCC, GMM-HMM)

Theoretical study and Python implementation comparing speech feature extraction (**FBANK** vs. **MFCC**) and statistical sequence modeling (**GMM** vs. **Left-to-Right GMM-HMM**).

## Visual Results

### 1. 40-Band FBANK vs. 13-Coefficient MFCC
![FBANK vs MFCC Spectrogram](results/fbank_vs_mfcc_spectrogram.png)

### 2. Feature Decorrelation via Discrete Cosine Transform (DCT)
![Feature Correlation Comparison](results/correlation_comparison.png)

## Repository Structure
- `docs/`: Literature review summaries (Davis & Mermelstein 1980, Rabiner 1989, Hinton et al. 2012).
- `src/`: Modular feature extractors (`features.py`), GMM-HMM wrappers (`models.py`), and experiment scripts (`run_demo.py`).
- `results/`: Saved spectrograms, correlation heatmaps, and evaluation plots.
- `notebooks/`: Interactive Jupyter notebooks for experiments.

## Setup & Usage
```bash
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
python src/run_demo.py