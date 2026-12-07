import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
# ============================================================
# SPECTRA - ADVANCED WIRELESS SIGNAL ANALYSIS
# MODULE: QPSK MODULATION AND DEMODULATION
# ============================================================
# STEP 1: PARAMETERS
NUM_BITS = 20000
EB_N0_DB = 10
RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)

# STEP 2: GENERATE RANDOM BINARY DATA

bits = rng.integers(0, 2, NUM_BITS)

# QPSK requires 2 bits per symbol
bit_pairs = bits.reshape(-1, 2)

# STEP 3: QPSK MODULATION

# First bit controls I component
# Second bit controls Q component

I = 1 - 2 * bit_pairs[:, 0]
Q = 1 - 2 * bit_pairs[:, 1]

# Normalize symbol power to 1
tx_symbols = (I + 1j * Q) / np.sqrt(2)

# STEP 4: AWGN CHANNEL

eb_n0_linear = 10 ** (EB_N0_DB / 10)

# Noise standard deviation for each real component
noise_std = np.sqrt(1 / (4 * eb_n0_linear))

noise = noise_std * (
    rng.standard_normal(len(tx_symbols))
    + 1j * rng.standard_normal(len(tx_symbols))
)

# Received signal
rx_symbols = tx_symbols + noise

# STEP 5: QPSK DEMODULATION

detected_I = (np.real(rx_symbols) < 0).astype(int)
detected_Q = (np.imag(rx_symbols) < 0).astype(int)

# Reconstruct received bits
rx_bits = np.column_stack(
    (detected_I, detected_Q)
).flatten()

# STEP 6: BIT ERROR RATE CALCULATION

bit_errors = np.sum(bits != rx_bits)

ber = bit_errors / NUM_BITS

# STEP 7: BER ANALYSIS AT DIFFERENT SNR VALUES

eb_n0_values = np.arange(0, 13, 2)
ber_values = []

for snr_db in eb_n0_values:

    snr_linear = 10 ** (snr_db / 10)

    std = np.sqrt(1 / (4 * snr_linear))

    test_noise = std * (
        rng.standard_normal(len(tx_symbols))
        + 1j * rng.standard_normal(len(tx_symbols))
    )

    test_rx = tx_symbols + test_noise

    test_I = (np.real(test_rx) < 0).astype(int)
    test_Q = (np.imag(test_rx) < 0).astype(int)

    test_bits = np.column_stack(
        (test_I, test_Q)
    ).flatten()

    errors = np.sum(bits != test_bits)

    ber_values.append(errors / NUM_BITS)

# STEP 8: DISPLAY RESULTS

print("=" * 55)
print("       SPECTRA - QPSK MODULATION ANALYSIS")
print("=" * 55)

print("Modulation Technique : QPSK")
print("Total Input Bits     :", NUM_BITS)
print("Bits Per Symbol      : 2")
print("Total QPSK Symbols   :", len(tx_symbols))
print("Input Eb/N0          :", EB_N0_DB, "dB")

print("\nTRANSMISSION RESULTS")
print("--------------------")

print("Total Bit Errors     :", bit_errors)
print("Bit Error Rate (BER) :", f"{ber:.6f}")
print("Successful Bits      :", NUM_BITS - bit_errors)

print("\nBER AT DIFFERENT Eb/N0 VALUES")
print("-----------------------------")

for snr, value in zip(eb_n0_values, ber_values):
    print(f"Eb/N0 = {snr:2d} dB | BER = {value:.6f}")

print("\nQPSK Modulation and Demodulation Completed!")
print("=" * 55)

# STEP 9: VISUALIZATION

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

# GRAPH 1: TRANSMITTED CONSTELLATION

axes[0, 0].scatter(
    np.real(tx_symbols[:1000]),
    np.imag(tx_symbols[:1000]),
    alpha=0.5,
    label="Transmitted Symbols"
)

axes[0, 0].set_title("QPSK Transmitted Constellation")
axes[0, 0].set_xlabel("In-phase (I)")
axes[0, 0].set_ylabel("Quadrature (Q)")
axes[0, 0].grid(True)
axes[0, 0].axhline(0)
axes[0, 0].axvline(0)
axes[0, 0].axis("equal")
axes[0, 0].legend()

# GRAPH 2: RECEIVED CONSTELLATION

axes[0, 1].scatter(
    np.real(rx_symbols[:1000]),
    np.imag(rx_symbols[:1000]),
    alpha=0.5,
    label="Received Symbols"
)

axes[0, 1].scatter(
    np.real(tx_symbols[:1000]),
    np.imag(tx_symbols[:1000]),
    marker="x",
    label="Ideal Symbols"
)

axes[0, 1].set_title("QPSK Received Constellation with Noise")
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
    label="Simulated QPSK BER"
)

axes[1, 0].set_title("QPSK BER Performance")
axes[1, 0].set_xlabel("Eb/N0 (dB)")
axes[1, 0].set_ylabel("Bit Error Rate")
axes[1, 0].grid(True, which="both")
axes[1, 0].legend()

# GRAPH 4: TRANSMITTED AND RECEIVED BITS

sample_count = 40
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
    "SPECTRA - QPSK Communication System",
    fontsize=15
)

plt.tight_layout()

# STEP 10: SAVE RESULTS

output_folder = Path("results")
output_folder.mkdir(parents=True, exist_ok=True)

output_path = output_folder / "qpsk_analysis.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")
print("\nGraph saved successfully:", output_path)
plt.show()