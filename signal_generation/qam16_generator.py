import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# SPECTRA - ADVANCED WIRELESS SIGNAL ANALYSIS
# MODULE: 16-QAM MODULATION AND DEMODULATION
# ============================================================

# STEP 1: PARAMETERS

NUM_BITS = 40000
EB_N0_DB = 15
RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)

# STEP 2: GENERATE RANDOM BINARY DATA

bits = rng.integers(0, 2, NUM_BITS)

# 16-QAM requires 4 bits per symbol
bit_groups = bits.reshape(-1, 4)

# STEP 3: GRAY-CODED 4-PAM MAPPING

# Mapping:
# 00 -> -3
# 01 -> -1
# 11 -> +1
# 10 -> +3

def gray_mapping(b1, b2):

    if b1 == 0 and b2 == 0:
        return -3
    elif b1 == 0 and b2 == 1:
        return -1
    elif b1 == 1 and b2 == 1:
        return 1
    else:
        return 3


# STEP 4: 16-QAM MODULATION

I_levels = np.array([
    gray_mapping(pair[0], pair[1])
    for pair in bit_groups
])

Q_levels = np.array([
    gray_mapping(pair[2], pair[3])
    for pair in bit_groups
])

# Normalize average symbol power to 1
tx_symbols = (I_levels + 1j * Q_levels) / np.sqrt(10)

# STEP 5: AWGN CHANNEL

eb_n0_linear = 10 ** (EB_N0_DB / 10)

# Noise standard deviation per real component
noise_std = np.sqrt(1 / (8 * eb_n0_linear))

noise = noise_std * (
    rng.standard_normal(len(tx_symbols))
    + 1j * rng.standard_normal(len(tx_symbols))
)

# Received signal
rx_symbols = tx_symbols + noise

# STEP 6: 16-QAM DEMODULATION

def inverse_gray_mapping(value):

    if value < -2:
        return [0, 0]
    elif value < 0:
        return [0, 1]
    elif value < 2:
        return [1, 1]
    else:
        return [1, 0]


# Recover I and Q levels
detected_I = np.real(rx_symbols) * np.sqrt(10)
detected_Q = np.imag(rx_symbols) * np.sqrt(10)

# Convert detected levels into bits
rx_groups = []

for i_value, q_value in zip(detected_I, detected_Q):

    i_bits = inverse_gray_mapping(i_value)
    q_bits = inverse_gray_mapping(q_value)

    rx_groups.append(i_bits + q_bits)

rx_bits = np.array(rx_groups).flatten()

# STEP 7: BIT ERROR RATE

bit_errors = np.sum(bits != rx_bits)
ber = bit_errors / NUM_BITS

# STEP 8: BER ANALYSIS AT DIFFERENT Eb/N0 VALUES

eb_n0_values = np.arange(0, 21, 3)
ber_values = []

for snr_db in eb_n0_values:

    snr_linear = 10 ** (snr_db / 10)

    std = np.sqrt(1 / (8 * snr_linear))

    test_noise = std * (
        rng.standard_normal(len(tx_symbols))
        + 1j * rng.standard_normal(len(tx_symbols))
    )

    test_rx = tx_symbols + test_noise

    test_I = np.real(test_rx) * np.sqrt(10)
    test_Q = np.imag(test_rx) * np.sqrt(10)

    test_groups = []

    for i_value, q_value in zip(test_I, test_Q):

        i_bits = inverse_gray_mapping(i_value)
        q_bits = inverse_gray_mapping(q_value)

        test_groups.append(i_bits + q_bits)

    test_bits = np.array(test_groups).flatten()

    errors = np.sum(bits != test_bits)

    ber_values.append(errors / NUM_BITS)

# STEP 9: DISPLAY RESULTS

print("=" * 60)
print("       SPECTRA - 16-QAM MODULATION ANALYSIS")
print("=" * 60)

print("Modulation Technique : 16-QAM")
print("Total Input Bits     :", NUM_BITS)
print("Bits Per Symbol      : 4")
print("Total Symbols        :", len(tx_symbols))
print("Input Eb/N0          :", EB_N0_DB, "dB")

print("\nTRANSMISSION RESULTS")
print("--------------------")

print("Total Bit Errors     :", bit_errors)
print("Successful Bits      :", NUM_BITS - bit_errors)
print("Bit Error Rate (BER) :", f"{ber:.6f}")

print("\nBER AT DIFFERENT Eb/N0 VALUES")
print("-----------------------------")

for snr, value in zip(eb_n0_values, ber_values):

    print(f"Eb/N0 = {snr:2d} dB | BER = {value:.6f}")

print("\n16-QAM Modulation and Demodulation Completed!")
print("=" * 60)

# STEP 10: VISUALIZATION

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

# GRAPH 1: TRANSMITTED CONSTELLATION

axes[0, 0].scatter(
    np.real(tx_symbols[:2000]),
    np.imag(tx_symbols[:2000]),
    alpha=0.5
)

axes[0, 0].set_title("16-QAM Transmitted Constellation")
axes[0, 0].set_xlabel("In-phase (I)")
axes[0, 0].set_ylabel("Quadrature (Q)")
axes[0, 0].grid(True)
axes[0, 0].axhline(0)
axes[0, 0].axvline(0)
axes[0, 0].axis("equal")

# GRAPH 2: RECEIVED CONSTELLATION

axes[0, 1].scatter(
    np.real(rx_symbols[:2000]),
    np.imag(rx_symbols[:2000]),
    alpha=0.4,
    label="Received Symbols"
)

ideal_points = np.array([
    (i + 1j * q) / np.sqrt(10)
    for i in [-3, -1, 1, 3]
    for q in [-3, -1, 1, 3]
])

axes[0, 1].scatter(
    np.real(ideal_points),
    np.imag(ideal_points),
    marker="x",
    s=70,
    label="Ideal Constellation"
)

axes[0, 1].set_title("16-QAM Received Constellation")
axes[0, 1].set_xlabel("In-phase (I)")
axes[0, 1].set_ylabel("Quadrature (Q)")
axes[0, 1].grid(True)
axes[0, 1].axhline(0)
axes[0, 1].axvline(0)
axes[0, 1].axis("equal")
axes[0, 1].legend()

# GRAPH 3: BER PERFORMANCE

axes[1, 0].semilogy(
    eb_n0_values,
    ber_values,
    marker="o",
    label="Simulated 16-QAM BER"
)

axes[1, 0].set_title("16-QAM BER Performance")
axes[1, 0].set_xlabel("Eb/N0 (dB)")
axes[1, 0].set_ylabel("Bit Error Rate")
axes[1, 0].grid(True, which="both")
axes[1, 0].legend()

# GRAPH 4: TRANSMITTED VS RECEIVED BITS

sample_count = 60
sample_index = np.arange(sample_count)

axes[1, 1].step(
    sample_index,
    bits[:sample_count],
    where="mid",
    label="Transmitted Bits"
)

axes[1, 1].step(
    sample_index,
    rx_bits[:sample_count],
    where="mid",
    linestyle="--",
    label="Received Bits"
)

axes[1, 1].set_title("Transmitted vs Received Bits")
axes[1, 1].set_xlabel("Bit Index")
axes[1, 1].set_ylabel("Binary Value")
axes[1, 1].set_yticks([0, 1])
axes[1, 1].grid(True)
axes[1, 1].legend()

plt.suptitle(
    "SPECTRA - 16-QAM Communication System",
    fontsize=15
)

plt.tight_layout()

# STEP 11: SAVE RESULTS

output_folder = Path("results")
output_folder.mkdir(parents=True, exist_ok=True)

output_path = output_folder / "qam16_analysis.png"

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

print("\nGraph saved successfully:", output_path)

plt.show()