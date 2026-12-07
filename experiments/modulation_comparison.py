import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# SPECTRA - MODULATION COMPARISON ENGINE
# ==========================================

rng = np.random.default_rng(42)

NUM_BITS = 100000
SNR_VALUES = np.arange(0, 16, 2)

# ------------------------------------------
# BPSK
# ------------------------------------------

def bpsk_simulation(bits, ebn0_db):

    symbols = 2 * bits - 1

    ebn0 = 10 ** (ebn0_db / 10)
    noise_std = np.sqrt(1 / (2 * ebn0))

    noise = rng.normal(0, noise_std, len(symbols))

    received = symbols + noise

    detected = (received >= 0).astype(int)

    return np.mean(bits != detected)


# ------------------------------------------
# QPSK (Gray coded)
# ------------------------------------------

def qpsk_simulation(bits, ebn0_db):

    groups = bits.reshape(-1, 2)

    i = 2 * groups[:, 0] - 1
    q = 2 * groups[:, 1] - 1

    symbols = (i + 1j * q) / np.sqrt(2)

    ebn0 = 10 ** (ebn0_db / 10)
    noise_std = np.sqrt(1 / (4 * ebn0))

    noise = noise_std * (
        rng.normal(size=len(symbols))
        + 1j * rng.normal(size=len(symbols))
    )

    received = symbols + noise

    detected_i = (np.real(received) >= 0).astype(int)
    detected_q = (np.imag(received) >= 0).astype(int)

    detected = np.column_stack(
        (detected_i, detected_q)
    ).flatten()

    return np.mean(bits != detected)


# ------------------------------------------
# 16-QAM (Gray coded)
# ------------------------------------------

def map_gray(a, b):

    if a == 0 and b == 0:
        return -3
    elif a == 0 and b == 1:
        return -1
    elif a == 1 and b == 1:
        return 1
    else:
        return 3


def inverse_gray(value):

    if value < -2:
        return [0, 0]
    elif value < 0:
        return [0, 1]
    elif value < 2:
        return [1, 1]
    else:
        return [1, 0]


def qam16_simulation(bits, ebn0_db):

    groups = bits.reshape(-1, 4)

    i_levels = np.array([
        map_gray(g[0], g[1]) for g in groups
    ])

    q_levels = np.array([
        map_gray(g[2], g[3]) for g in groups
    ])

    symbols = (i_levels + 1j * q_levels) / np.sqrt(10)

    ebn0 = 10 ** (ebn0_db / 10)

    noise_std = np.sqrt(1 / (8 * ebn0))

    noise = noise_std * (
        rng.normal(size=len(symbols))
        + 1j * rng.normal(size=len(symbols))
    )

    received = symbols + noise

    detected_i = np.real(received) * np.sqrt(10)
    detected_q = np.imag(received) * np.sqrt(10)

    detected_bits = []

    for i, q in zip(detected_i, detected_q):

        detected_bits.extend(inverse_gray(i))
        detected_bits.extend(inverse_gray(q))

    detected_bits = np.array(detected_bits)

    return np.mean(bits != detected_bits)


# ------------------------------------------
# MAIN COMPARISON
# ------------------------------------------

bpsk_ber = []
qpsk_ber = []
qam16_ber = []

for snr in SNR_VALUES:

    bits_bpsk = rng.integers(0, 2, NUM_BITS)

    bits_qpsk = rng.integers(0, 2, NUM_BITS // 2 * 2)

    bits_qam = rng.integers(0, 2, NUM_BITS // 4 * 4)

    bpsk_ber.append(
        bpsk_simulation(bits_bpsk, snr)
    )

    qpsk_ber.append(
        qpsk_simulation(bits_qpsk, snr)
    )

    qam16_ber.append(
        qam16_simulation(bits_qam, snr)
    )

    print(
        f"SNR: {snr:2d} dB | "
        f"BPSK: {bpsk_ber[-1]:.6f} | "
        f"QPSK: {qpsk_ber[-1]:.6f} | "
        f"16-QAM: {qam16_ber[-1]:.6f}"
    )


# ------------------------------------------
# VISUALIZATION
# ------------------------------------------

plt.figure(figsize=(10, 6))

plt.semilogy(
    SNR_VALUES, bpsk_ber,
    marker="o", label="BPSK"
)

plt.semilogy(
    SNR_VALUES, qpsk_ber,
    marker="s", label="QPSK"
)

plt.semilogy(
    SNR_VALUES, qam16_ber,
    marker="^", label="16-QAM"
)

plt.title("SPECTRA - BER Performance Comparison")
plt.xlabel("Eb/N0 (dB)")
plt.ylabel("Bit Error Rate (BER)")

plt.grid(True, which="both")
plt.legend()

plt.tight_layout()

# ------------------------------------------
# SAVE RESULTS
# ------------------------------------------

output_folder = Path("results")
output_folder.mkdir(exist_ok=True)

plt.savefig(
    output_folder / "modulation_comparison.png",
    dpi=300
)

print("\nComparison completed successfully!")
print("Graph saved in results/modulation_comparison.png")
plt.show()