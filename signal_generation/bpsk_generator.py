import numpy as np
import matplotlib.pyplot as plt
# SPECTRA - BPSK Signal Generator
# 1. Generate random binary data
num_bits = 100
bits = np.random.randint(0, 2, num_bits)
# 2. BPSK modulation
# Bit 0 -> +1
# Bit 1 -> -1
bpsk_symbols = 1 - 2 * bits
# 3. Add Gaussian noise
snr_db = 10
snr_linear = 10 ** (snr_db / 10)
noise_power = 1 / snr_linear
noise = np.sqrt(noise_power / 2) * (
    np.random.randn(num_bits)
    + 1j * np.random.randn(num_bits)
)
received_signal = bpsk_symbols + noise
# 4. Display first 20 transmitted bits
print("SPECTRA - BPSK Signal Generation")
print("--------------------------------")
print("Original Bits:", bits[:20])
print("BPSK Symbols:", bpsk_symbols[:20])
print("SNR:", snr_db, "dB")
# 5. Plot constellation diagram
plt.figure(figsize=(7, 5))
plt.scatter(
    received_signal.real,
    received_signal.imag,
    color="blue",
    label="Received BPSK"
)
plt.axhline(0)
plt.axvline(0)
plt.xlabel("In-phase (I)")
plt.ylabel("Quadrature (Q)")
plt.title("SPECTRA - BPSK Constellation Diagram")
plt.grid(True)
plt.legend()
plt.show()