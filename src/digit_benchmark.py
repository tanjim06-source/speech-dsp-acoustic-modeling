import glob
import os
import librosa
import numpy as np
from sklearn.metrics import accuracy_score, classification_report

from features import extract_mfcc_39
from models import build_left_to_right_gmmhmm

# 1. Load FSDD dataset (recordings named like: 0_jackson_0.wav)
wav_files = glob.glob("data/fsdd/recordings/*.wav")
if not wav_files:
    raise FileNotFoundError(
        "Dataset not found. Run: git clone https://github.com/Jakobovski/free-spoken-digit-dataset.git data/fsdd"
    )

train_data = {d: [] for d in range(10)}
test_files = []

print(f"Extracting 39-dim MFCC features from {len(wav_files)} audio files...")
for path in wav_files:
    filename = os.path.basename(path)
    parts = filename.replace(".wav", "").split("_")
    digit = int(parts[0])
    speaker = parts[1]

    y, sr = librosa.load(path, sr=8000)
    mfcc = extract_mfcc_39(y, sr=sr, n_mfcc=13)

    # Hold out speaker 'jackson' as unseen test speaker; train on all other speakers
    if speaker == "jackson":
        test_files.append((digit, mfcc))
    else:
        train_data[digit].append(mfcc)

# 2. Train 10 separate Left-to-Right GMM-HMMs (one model per digit 0-9)
digit_models = {}
for digit in range(10):
    sequences = train_data[digit]
    X_concat = np.vstack(sequences)
    lengths = [len(seq) for seq in sequences]

    model = build_left_to_right_gmmhmm(n_states=4, n_mix=2, n_iter=25)
    model.fit(X_concat, lengths=lengths)
    digit_models[digit] = model
    print(f"Trained GMM-HMM for digit {digit} ({len(sequences)} utterances)")

# 3. Evaluate on unseen speaker ('jackson') by scoring log-likelihood across all 10 models
y_true, y_pred = [], []
for true_digit, mfcc in test_files:
    scores = {d: model.score(mfcc) for d, model in digit_models.items()}
    predicted_digit = max(scores, key=scores.get)
    y_true.append(true_digit)
    y_pred.append(predicted_digit)

acc = accuracy_score(y_true, y_pred)
print(f"\nSpeaker-Independent Test Accuracy (39-dim MFCC + GMM-HMM): {acc * 100:.2f}%\n")
print(classification_report(y_true, y_pred))