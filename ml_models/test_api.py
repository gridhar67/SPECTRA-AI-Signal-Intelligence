import numpy as np
import json
from urllib.request import Request, urlopen

# SPECTRA API address
API_URL = "http://127.0.0.1:8000/predict_signal"

rng = np.random.default_rng(42)


def generate_signal(modulation, count=256, snr_db=15):

    if modulation == "BPSK":
        bits = rng.integers(0, 2, count)
        signal = (2 * bits - 1).astype(complex)

    elif modulation == "QPSK":
        bits = rng.integers(0, 2, count * 2)
        groups = bits.reshape(-1, 2)

        i = 2 * groups[:, 0] - 1
        q = 2 * groups[:, 1] - 1

        signal = (i + 1j * q) / np.sqrt(2)

    elif modulation == "16-QAM":
        bits = rng.integers(0, 2, count * 4)
        groups = bits.reshape(-1, 4)

        mapping = {
            (0, 0): -3,
            (0, 1): -1,
            (1, 1): 1,
            (1, 0): 3
        }

        i = np.array([
            mapping[tuple(g[:2])] for g in groups
        ])

        q = np.array([
            mapping[tuple(g[2:])] for g in groups
        ])

        signal = (i + 1j * q) / np.sqrt(10)

    else:
        raise ValueError("Unknown modulation")

    # Random phase rotation
    phase = rng.uniform(0, 2 * np.pi)
    signal = signal * np.exp(1j * phase)

    # Add AWGN noise
    snr_linear = 10 ** (snr_db / 10)
    noise_std = np.sqrt(1 / (2 * snr_linear))

    noise = noise_std * (
        rng.standard_normal(count)
        + 1j * rng.standard_normal(count)
    )

    return signal + noise


def test_prediction(modulation):

    signal = generate_signal(modulation)

    payload = {
        "i_samples": signal.real.tolist(),
        "q_samples": signal.imag.tolist()
    }

    request = Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urlopen(request) as response:
            result = json.loads(response.read().decode())

        print("\nActual modulation:", modulation)
        print("Predicted modulation:",
              result["predicted_modulation"])
        print("Confidence:", result["confidence"])
        print("Status:", result["status"])
        print("-" * 45)

    except Exception as error:
        print("API test failed:", error)


print("=" * 45)
print(" SPECTRA RAW SIGNAL API TEST")
print("=" * 45)

for modulation in ["BPSK", "QPSK", "16-QAM"]:
    test_prediction(modulation)

print("\nSPECTRA API TEST COMPLETED!")