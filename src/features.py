import librosa
import numpy as np


def extract_fbank(
    y: np.ndarray,
    sr: int = 16000,
    n_mels: int = 40,
    win_ms: float = 25.0,
    hop_ms: float = 10.0,
) -> np.ndarray:
    """Extracts Log Mel-Filter Bank (FBANK) features. Shape: (n_frames, n_mels)."""
    win_length = int(sr * win_ms / 1000)
    hop_length = int(sr * hop_ms / 1000)
    mel_spec = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=512,
        hop_length=hop_length,
        win_length=win_length,
        n_mels=n_mels,
    )
    fbank = librosa.power_to_db(mel_spec, ref=np.max)
    return fbank.T


def extract_mfcc_39(
    y: np.ndarray,
    sr: int = 16000,
    n_mfcc: int = 13,
    n_mels: int = 40,
) -> np.ndarray:
    """Extracts 39-dim MFCCs (13 static + 13 delta + 13 delta-delta). Shape: (n_frames, 39)."""
    fbank = extract_fbank(y=y, sr=sr, n_mels=n_mels).T
    mfcc_static = librosa.feature.mfcc(S=fbank, n_mfcc=n_mfcc)
    mfcc_delta = librosa.feature.delta(mfcc_static)
    mfcc_delta2 = librosa.feature.delta(mfcc_static, order=2)
    return np.vstack([mfcc_static, mfcc_delta, mfcc_delta2]).T