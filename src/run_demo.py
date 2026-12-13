import librosa
import matplotlib.pyplot as plt
import numpy as np

from features import extract_fbank, extract_mfcc_39
from models import build_left_to_right_gmmhmm

# 1. Load built-in speech sample from librosa (no external download needed)
y, sr = librosa.load(librosa.example("libri1"), sr=16000, duration=3.0)

# 2. Extract FBANK (40-dim) and MFCC (39-dim)
fbank = extract_fbank(y, sr=sr, n_mels=40)
mfcc_39 = extract_mfcc_39(y, sr=sr, n_mfcc=13)
mfcc_static = mfcc_39[:, :13]

# 3. Plot 1: FBANK vs MFCC Heatmaps
fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
im1 = axes[0].imshow(fbank.T, aspect="auto", origin="lower", cmap="magma")
axes[0].set_title("40-Band Log Mel-Filter Bank (FBANK)")
axes[0].set_ylabel("Mel Filter Band")
fig.colorbar(im1, ax=axes[0], format="%+2.0f dB")

im2 = axes[1].imshow(mfcc_static.T, aspect="auto", origin="lower", cmap="coolwarm")
axes[1].set_title("13-Coefficient MFCC (Post-DCT)")
axes[1].set_ylabel("Cepstral Coefficient")
axes[1].set_xlabel("Frame Index (10 ms step)")
fig.colorbar(im2, ax=axes[1])
plt.tight_layout()
plt.savefig("results/fbank_vs_mfcc_spectrogram.png", dpi=200)
plt.close()

# 4. Plot 2: Feature Correlation Matrices (Visualizing DCT Decorrelation)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
c1 = axes[0].imshow(np.corrcoef(fbank.T), vmin=-1, vmax=1, cmap="RdBu_r")
axes[0].set_title("FBANK Correlation (Strong Off-Diagonal)")
axes[0].set_xlabel("Filter Band")
axes[0].set_ylabel("Filter Band")

c2 = axes[1].imshow(np.corrcoef(mfcc_static.T), vmin=-1, vmax=1, cmap="RdBu_r")
axes[1].set_title("MFCC Correlation (Decorrelated Diagonal)")
axes[1].set_xlabel("MFCC Index")
axes[1].set_ylabel("MFCC Index")
fig.colorbar(c2, ax=axes.ravel().tolist(), shrink=0.8)
plt.savefig("results/correlation_comparison.png", dpi=200, bbox_inches="tight")
plt.close()

# 5. Fit Left-to-Right GMM-HMM & Decode Viterbi State Sequence
model = build_left_to_right_gmmhmm(n_states=4, n_mix=2, n_iter=30)
model.fit(mfcc_39)
log_prob, states = model.decode(mfcc_39, algorithm="viterbi")

print(f"FBANK shape: {fbank.shape}")
print(f"MFCC-39 shape: {mfcc_39.shape}")
print(f"GMM-HMM Log-Likelihood: {log_prob:.2f}")
print("First 25 Viterbi decoded states:", states[:25])
print("Saved plots to results/ folder.")