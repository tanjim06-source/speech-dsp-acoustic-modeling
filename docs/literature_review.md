# Literature Review: Acoustic Features & Statistical Sequence Models

## 1. Mel-Frequency Cepstral Coefficients (MFCC)
- **Paper:** Davis, S., & Mermelstein, P. (1980). *Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences.* IEEE Transactions on Acoustics, Speech, and Signal Processing, 28(4), 357–366.
- **Core Contribution:** Introduced Mel-spaced triangular filter banks followed by a Discrete Cosine Transform (DCT) to separate vocal tract envelope information from pitch excitation and decorrelate spectral bands.

## 2. Hidden Markov Models & GMM-HMM Architecture
- **Paper:** Rabiner, L. R. (1989). *A tutorial on hidden Markov models and selected applications in speech recognition.* Proceedings of the IEEE, 77(2), 257–286.
- **Core Contribution:** Formalized the three canonical HMM problems—Evaluation (Forward-Backward), Decoding (Viterbi), and Training (Baum-Welch)—and left-to-right Bakis topologies for speech.

## 3. Shift from MFCC + GMM-HMM to FBANK + Deep Neural Networks
- **Paper:** Hinton, G., et al. (2012). *Deep Neural Networks for Acoustic Modeling in Speech Recognition.* IEEE Signal Processing Magazine, 29(6), 82–97.
- **Core Contribution:** Demonstrated why neural networks outperform diagonal-covariance GMMs when fed correlated Log Mel-Filter Bank (FBANK) energies directly without DCT compression.