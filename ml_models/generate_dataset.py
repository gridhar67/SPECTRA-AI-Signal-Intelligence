import numpy as np
import pandas as pd
from pathlib import Path

# ==========================================
# SPECTRA - ML DATASET GENERATOR
# Automatic Modulation Classification
# ==========================================

rng = np.random.default_rng(42)

NUM_SAMPLES = 256
SNR_LEVELS = [-4, 0, 4, 8, 12, 16, 20]
SAMPLES_PER_CLASS_PER_SNR = 300

# ==========================================
# 1. SIGNAL GENERATION
# ==========================================

def generate_symbols(modulation, count):

    bits = rng.integers(0, 2, count * {
        "BPSK": 1,
        "QPSK": 2,
        "16-QAM": 4
    }[modulation])

    if modulation == "BPSK":

        return (2 * bits - 1).astype(complex)

    elif modulation == "QPSK":

        groups = bits.reshape(-1, 2)

        i = 2 * groups[:, 0] - 1
        q = 2 * groups[:, 1] - 1

        return (i + 1j * q) / np.sqrt(2)

    elif modulation == "16-QAM":

        groups = bits.reshape(-1, 4)

        def gray_map(a, b):

            mapping = {
                (0, 0): -3,
                (0, 1): -1,
                (1, 1): 1,
                (1, 0): 3
            }

            return mapping[(int(a), int(b))]

        i = np.array([
            gray_map(g[0], g[1]) for g in groups
        ])

        q = np.array([
            gray_map(g[2], g[3]) for g in groups
        ])

        return (i + 1j * q) / np.sqrt(10)

    raise ValueError("Unknown modulation")


# ==========================================
# 2. ADD AWGN NOISE
# ==========================================

def add_awgn(signal, snr_db):

    snr_linear = 10 ** (snr_db / 10)

    noise_std = np.sqrt(1 / (2 * snr_linear))

    noise = noise_std * (
        rng.standard_normal(len(signal))
        + 1j * rng.standard_normal(len(signal))
    )

    return signal + noise


# ==========================================
# 3. FEATURE EXTRACTION
# ==========================================

def extract_features(signal):

    amplitude = np.abs(signal)

    phase = np.angle(signal)

    phase_difference = np.angle(
        signal[1:] * np.conj(signal[:-1])
    )

    power = amplitude ** 2

    fft_values = np.abs(np.fft.fft(signal)) ** 2

    fft_values = fft_values / (np.sum(fft_values) + 1e-12)

    spectral_entropy = -np.sum(
        fft_values * np.log2(fft_values + 1e-12)
    )

    return {

        "amplitude_mean": np.mean(amplitude),

        "amplitude_std": np.std(amplitude),

        "amplitude_skew": (
            np.mean((amplitude - np.mean(amplitude)) ** 3)
            / (np.std(amplitude) ** 3 + 1e-12)
        ),

        "amplitude_kurtosis": (
            np.mean((amplitude - np.mean(amplitude)) ** 4)
            / (np.std(amplitude) ** 4 + 1e-12)
        ),

        "power_mean": np.mean(power),

        "power_std": np.std(power),

        "real_std": np.std(np.real(signal)),

        "imag_std": np.std(np.imag(signal)),

        "phase_mean": np.mean(np.abs(phase)),

        "phase_difference_mean": np.mean(np.abs(phase_difference)),

        "phase_difference_std": np.std(phase_difference),

        "real_kurtosis": (
            np.mean((np.real(signal) - np.mean(np.real(signal))) ** 4)
            / (np.std(np.real(signal)) ** 4 + 1e-12)
        ),

        "imag_kurtosis": (
            np.mean((np.imag(signal) - np.mean(np.imag(signal))) ** 4)
            / (np.std(np.imag(signal)) ** 4 + 1e-12)
        ),

        "fft_peak": np.max(fft_values),

        "spectral_entropy": spectral_entropy
    }


# ==========================================
# 4. GENERATE DATASET
# ==========================================

modulations = ["BPSK", "QPSK", "16-QAM"]

dataset = []

print("=" * 55)
print("SPECTRA - ML DATASET GENERATION")
print("=" * 55)

for modulation in modulations:

    print("\nGenerating:", modulation)

    for snr in SNR_LEVELS:

        for sample in range(SAMPLES_PER_CLASS_PER_SNR):

            tx_signal = generate_symbols(
                modulation,
                NUM_SAMPLES
            )

            # Random phase rotation
            phase_offset = rng.uniform(0, 2 * np.pi)

            tx_signal = tx_signal * np.exp(1j * phase_offset)

            rx_signal = add_awgn(tx_signal, snr)

            features = extract_features(rx_signal)

            features["SNR_dB"] = snr

            features["Modulation"] = modulation

            dataset.append(features)

    print("Completed:", modulation)


# ==========================================
# 5. SAVE DATASET
# ==========================================

df = pd.DataFrame(dataset)

output_folder = Path("results")
output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "spectra_dataset.csv"

df.to_csv(output_file, index=False)

# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

print("\n" + "=" * 55)

print("DATASET GENERATED SUCCESSFULLY!")

print("=" * 55)

print("\nDataset shape:", df.shape)

print("\nModulation distribution:")

print(df["Modulation"].value_counts())

print("\nSNR distribution:")

print(df["SNR_dB"].value_counts().sort_index())

print("\nDataset preview:")

print(df.head())

print("\nSaved at:", output_file)

print("\nSPECTRA DATASET GENERATION COMPLETED!")