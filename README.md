# Speech DSP & Acoustic Modeling (FBANK, MFCC, GMM-HMM)

Theoretical study and Python implementation comparing speech feature extraction (**FBANK** vs. **MFCC**) and statistical sequence modeling (**GMM** vs. **Left-to-Right GMM-HMM**) for isolated speech recognition.

## Overview
- **Feature Extraction (`src/features.py`):** Compares 40-band Log Mel-Filter Bank energies (**FBANK**) against 39-dimensional Mel-Frequency Cepstral Coefficients (**13 static + 13 $\Delta$ + 13 $\Delta\Delta$ MFCCs**) extracted using 25 ms framing and 10 ms hop intervals.
- **Acoustic & Sequence Modeling (`src/models.py`):** Contrasts static Gaussian Mixture Models (**GMMs**) with left-to-right Bakis topology **GMM-HMMs** trained via Baum-Welch (EM) and decoded via the Viterbi algorithm.
- **Speaker-Independent Benchmark (`src/digit_benchmark.py`):** Evaluates 10 class-specific GMM-HMMs on the Free Spoken Digit Dataset (FSDD) with an unseen test speaker held out.

---

## Visual Results

### 1. 40-Band FBANK vs. 13-Coefficient MFCC
![FBANK vs MFCC Spectrogram](results/fbank_vs_mfcc_spectrogram.png)

### 2. Feature Decorrelation via Discrete Cosine Transform (DCT)
![Feature Correlation Comparison](results/correlation_comparison.png)

---

## Speaker-Independent Benchmark (FSDD Dataset)
Trained 10 separate left-to-right GMM-HMM models (4 hidden states, 2 diagonal-covariance Gaussian mixtures per state) on 39-dimensional MFCC features across 5 training speakers (2,500 utterances) and evaluated on an unseen test speaker (`jackson`, 500 utterances at 8 kHz):

| Metric | Score |
| :--- | :---: |
| **Overall Accuracy** | **93.0%** |
| **Macro Avg Precision** | **0.94** |
| **Macro Avg Recall** | **0.93** |
| **Macro Avg F1-Score** | **0.93** |
| **Highest F1 Digits** | `8` & `9` (**0.94** F1) |
| **Primary Acoustic Confusion** | `6` vs. `7` (shared initial `/s/` fricative with 4 kHz Nyquist cutoff) |

---

## Repository Structure
```text
speech-dsp-acoustic-modeling/
├── docs/
│   └── literature_review.md          # Summaries of Davis & Mermelstein (1980), Rabiner (1989), Hinton et al. (2012)
├── notebooks/                        # Interactive notebooks for exploratory analysis
├── results/
│   ├── fbank_vs_mfcc_spectrogram.png # Time-frequency comparison of FBANK vs. MFCC
│   └── correlation_comparison.png    # Covariance matrix before vs. after DCT
├── src/
│   ├── features.py                   # Modular FBANK and 39-dim MFCC extractors
│   ├── models.py                     # Standalone GMM and Left-to-Right GMM-HMM wrappers
│   ├── run_demo.py                   # Generates comparison plots & runs Viterbi state decoding
│   └── digit_benchmark.py            # 10-digit speaker-independent FSDD classifier benchmark
├── .gitignore
├── requirements.txt
└── README.md