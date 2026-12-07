import numpy as np
import matplotlib.pyplot as plt
# =====================================================
# SPECTRA - ADVANCED WIRELESS SIGNAL ANALYSIS
# MODULE: FFT (FAST FOURIER TRANSFORM)
# =====================================================
# STEP 1: SIGNAL PARAMETERS
SAMPLING_FREQUENCY = 1000
SIGNAL_DURATION = 1.0
# STEP 2: GENERATE TIME AXIS
t = np.arange(
    0,
    SIGNAL_DURATION,
    1 / SAMPLING_FREQUENCY
)
# STEP 3: GENERATE TWO FREQUENCY COMPONENTS
frequency_1 = 50
frequency_2 = 120
amplitude_1 = 1.0
amplitude_2 = 0.5
signal_1 = amplitude_1 * np.sin(
    2 * np.pi * frequency_1 * t
)
signal_2 = amplitude_2 * np.sin(
    2 * np.pi * frequency_2 * t
)

# STEP 4: COMBINE BOTH SIGNALS
transmitted_signal = signal_1 + signal_2

# STEP 5: ADD GAUSSIAN NOISE
snr_db = 20

signal_power = np.mean(transmitted_signal ** 2)
snr_linear = 10 ** (snr_db / 10)
noise_power = signal_power / snr_linear

noise = np.sqrt(noise_power) * np.random.randn(
    len(transmitted_signal)
)

received_signal = transmitted_signal + noise

# STEP 6: APPLY FFT
N = len(received_signal)

fft_result = np.fft.fft(received_signal)

# STEP 7: CALCULATE FREQUENCY AXIS
frequencies = np.fft.fftfreq(
    N,
    d=1 / SAMPLING_FREQUENCY
)

# STEP 8: CALCULATE FFT MAGNITUDE
magnitude = np.abs(fft_result) / N

# STEP 9: EXTRACT POSITIVE FREQUENCIES
positive_frequencies = frequencies[:N // 2]

positive_magnitude = (
    2 * magnitude[:N // 2]
)

# STEP 10: FIND DOMINANT FREQUENCIES
peak_indices = np.argsort(
    positive_magnitude
)[-5:][::-1]

# STEP 11: DISPLAY ANALYSIS RESULTS
print("=" * 55)
print("       SPECTRA - FFT SIGNAL ANALYSIS")
print("=" * 55)

print(f"Sampling Frequency : {SAMPLING_FREQUENCY} Hz")
print(f"Signal Duration    : {SIGNAL_DURATION} seconds")
print(f"Total Samples      : {N}")
print(f"Input SNR          : {snr_db} dB")

print("\nOriginal Signal Frequencies:")
print(f"Frequency 1        : {frequency_1} Hz")
print(f"Frequency 2        : {frequency_2} Hz")

print("\nDetected Dominant Frequencies:")

for index in peak_indices:
    print(
        f"{positive_frequencies[index]:.2f} Hz "
        f"| Magnitude: {positive_magnitude[index]:.4f}"
    )

print("\nFFT Analysis Completed Successfully!")
print("=" * 55)

# STEP 12: VISUALIZATION
plt.figure(figsize=(12, 9))

# TIME DOMAIN - ORIGINAL SIGNAL
plt.subplot(3, 1, 1)

plt.plot(
    t,
    transmitted_signal,
    label="Original Signal"
)

plt.title("SPECTRA - Original Time Domain Signal")
plt.xlabel("Time (Seconds)")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True)

# TIME DOMAIN - RECEIVED SIGNAL
plt.subplot(3, 1, 2)

plt.plot(
    t,
    received_signal,
    color="orange",
    label="Received Signal with Noise"
)

plt.title("Received Signal with AWGN Noise")
plt.xlabel("Time (Seconds)")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True)

# FREQUENCY DOMAIN - FFT
plt.subplot(3, 1, 3)

plt.plot(
    positive_frequencies,
    positive_magnitude,
    color="green",
    label="FFT Spectrum"
)

plt.title("Frequency Domain - FFT Analysis")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.xlim(0, 200)
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "results/fft_analysis.png",
    dpi=300
)
plt.show()
print("\nFFT Graph saved in results/fft_analysis.png")