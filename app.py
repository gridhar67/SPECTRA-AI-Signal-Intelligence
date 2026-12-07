import joblib
import numpy as np
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ==========================================
# SPECTRA - AI SIGNAL INTELLIGENCE API
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "ml_models" / "spectra_model.pkl"

app = FastAPI(
    title="SPECTRA AI & Signal Processing API",
    description="AI Modulation Classification, FFT, STFT, SNR Testing and Explainable AI",
    version="4.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# LOAD EXISTING TRAINED MODEL
# ==========================================

try:
    saved_data = joblib.load(MODEL_PATH)

    model = saved_data["model"]
    FEATURES = saved_data["features"]
    CLASSES = saved_data["classes"]

    print("SPECTRA AI model loaded successfully!")
    print("Supported classes:", CLASSES)
    print("Feature count:", len(FEATURES))

except Exception as error:
    raise RuntimeError(f"Model loading failed: {error}")


# ==========================================
# INPUT DATA MODELS
# ==========================================

class SignalInput(BaseModel):
    features: dict[str, float]


class RawSignalInput(BaseModel):
    i_samples: list[float]
    q_samples: list[float]


class FFTInput(BaseModel):
    sampling_frequency: int = 1000
    duration: float = 1.0
    frequency_1: float = 50.0
    frequency_2: float = 120.0
    amplitude_1: float = 1.0
    amplitude_2: float = 0.5
    snr_db: float = 20.0


class SignalGenerationInput(BaseModel):
    modulation: str = "BPSK"
    num_symbols: int = 100
    snr_db: float = 10.0


class SignalAnalysisInput(RawSignalInput):
    sampling_frequency: float = 1000.0
    frame_length: int = 128
    hop_length: int = 32


class SNRTestInput(RawSignalInput):
    snr_levels: list[float] = Field(
        default_factory=lambda: [-5, 0, 5, 10, 15, 20, 25, 30]
    )
    true_modulation: str | None = None


# ==========================================
# COMMON VALIDATION
# ==========================================

def validate_iq(i_samples, q_samples, minimum=2):

    if len(i_samples) != len(q_samples):
        raise HTTPException(
            status_code=400,
            detail="I and Q sample lengths must match"
        )

    if len(i_samples) < minimum:
        raise HTTPException(
            status_code=400,
            detail=f"At least {minimum} samples are required"
        )

    i_values = np.asarray(i_samples, dtype=float)
    q_values = np.asarray(q_samples, dtype=float)

    if (
        not np.isfinite(i_values).all()
        or not np.isfinite(q_values).all()
    ):
        raise HTTPException(
            status_code=400,
            detail="Signal samples must be finite numbers"
        )

    return i_values + 1j * q_values


# ==========================================
# HOME API
# ==========================================

@app.get("/")
def home():

    return {
        "project": "SPECTRA",
        "message": "SPECTRA AI Signal Intelligence API is running",
        "status": "online",
        "version": "4.0.0",
        "modules": [
            "AI Modulation Classification",
            "Automatic Feature Extraction",
            "FFT Signal Analysis",
            "STFT Spectrogram",
            "AI Feature Importance",
            "SNR Performance Testing",
            "Digital Signal Generation"
        ]
    }


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": True,
        "supported_modulations": list(CLASSES),
        "feature_count": len(FEATURES),
        "fft_module": "available",
        "stft_module": "available",
        "explainable_ai": "available",
        "snr_testing": "available",
        "signal_generation": "available"
    }


# ==========================================
# AUTOMATIC SIGNAL FEATURE EXTRACTION
# ==========================================

def extract_signal_features(signal):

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

    real_part = np.real(signal)
    imag_part = np.imag(signal)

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

        "real_std": np.std(real_part),
        "imag_std": np.std(imag_part),

        "phase_mean": np.mean(np.abs(phase)),

        "phase_difference_mean": np.mean(
            np.abs(phase_difference)
        ),

        "phase_difference_std": np.std(phase_difference),

        "real_kurtosis": (
            np.mean((real_part - np.mean(real_part)) ** 4)
            / (np.std(real_part) ** 4 + 1e-12)
        ),

        "imag_kurtosis": (
            np.mean((imag_part - np.mean(imag_part)) ** 4)
            / (np.std(imag_part) ** 4 + 1e-12)
        ),

        "fft_peak": np.max(fft_values),
        "spectral_entropy": spectral_entropy
    }


# ==========================================
# COMMON PREDICTION FUNCTION
# ==========================================

def classify_features(features):

    try:
        values = [features[name] for name in FEATURES]

        if not np.isfinite(values).all():
            raise HTTPException(
                status_code=400,
                detail="Feature values must be finite numbers"
            )

        input_data = np.asarray(
            values,
            dtype=float
        ).reshape(1, -1)

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        confidence = {
            str(label): round(float(probability) * 100, 2)
            for label, probability in zip(
                model.classes_,
                probabilities
            )
        }

        return {
            "project": "SPECTRA",
            "predicted_modulation": str(prediction),
            "confidence": confidence,
            "status": "success"
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# ==========================================
# FEATURE-BASED PREDICTION
# ==========================================

@app.post("/predict")
def predict(data: SignalInput):

    missing_features = [
        feature for feature in FEATURES
        if feature not in data.features
    ]

    if missing_features:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Missing signal features",
                "missing_features": missing_features
            }
        )

    return classify_features(data.features)


# ==========================================
# RAW I/Q SIGNAL PREDICTION
# ==========================================

@app.post("/predict_signal")
def predict_signal(data: RawSignalInput):

    signal = validate_iq(
        data.i_samples,
        data.q_samples
    )

    features = extract_signal_features(signal)

    result = classify_features(features)

    result["extracted_features"] = {
        name: float(value)
        for name, value in features.items()
    }

    return result


# ==========================================
# NEW: AI MODEL EXPLAINABILITY
# ==========================================

@app.get("/model_insights")
def model_insights():

    if not hasattr(model, "feature_importances_"):
        raise HTTPException(
            status_code=500,
            detail="This model does not support feature importance"
        )

    importances = model.feature_importances_

    if len(importances) != len(FEATURES):
        raise HTTPException(
            status_code=500,
            detail="Model feature count does not match saved feature names"
        )

    ranked_features = sorted(
        [
            {
                "feature": str(name),
                "importance": round(float(value), 6),
                "importance_percent": round(float(value) * 100, 2)
            }
            for name, value in zip(FEATURES, importances)
        ],
        key=lambda item: item["importance"],
        reverse=True
    )

    return {
        "project": "SPECTRA",
        "status": "success",
        "model_type": type(model).__name__,
        "number_of_trees": getattr(model, "n_estimators", None),
        "supported_classes": [str(value) for value in CLASSES],
        "total_features": len(FEATURES),
        "feature_importance": ranked_features
    }


# ==========================================
# NEW: FFT + REAL STFT SPECTROGRAM
# ==========================================

@app.post("/signal_analysis")
def signal_analysis(data: SignalAnalysisInput):

    signal = validate_iq(
        data.i_samples,
        data.q_samples,
        minimum=8
    )

    fs = data.sampling_frequency
    frame_length = data.frame_length
    hop_length = data.hop_length

    if not np.isfinite(fs) or fs <= 0:
        raise HTTPException(
            status_code=400,
            detail="Sampling frequency must be positive"
        )

    if frame_length < 8 or frame_length > 1024:
        raise HTTPException(
            status_code=400,
            detail="Frame length must be between 8 and 1024"
        )

    if hop_length < 1 or hop_length > frame_length:
        raise HTTPException(
            status_code=400,
            detail="Hop length must be between 1 and frame length"
        )

    if len(signal) < frame_length:
        raise HTTPException(
            status_code=400,
            detail="Signal length must be at least the frame length"
        )

    # Full-signal FFT
    fft_size = len(signal)

    window = np.hanning(fft_size)

    fft_values = np.fft.fftshift(
        np.fft.fft(signal * window)
    )

    fft_frequencies = np.fft.fftshift(
        np.fft.fftfreq(fft_size, d=1 / fs)
    )

    fft_magnitude = (
        np.abs(fft_values) / (np.sum(window) + 1e-12)
    )

    fft_magnitude_db = 20 * np.log10(
        fft_magnitude / (np.max(fft_magnitude) + 1e-12) + 1e-12
    )

    peak_indices = np.argsort(fft_magnitude)[-5:][::-1]

    peaks = [
        {
            "frequency": round(float(fft_frequencies[index]), 3),
            "magnitude": round(float(fft_magnitude[index]), 6)
        }
        for index in peak_indices
    ]

    # Short-Time Fourier Transform
    stft_window = np.hanning(frame_length)

    stft_frames = []
    time_bins = []

    for start in range(
        0,
        len(signal) - frame_length + 1,
        hop_length
    ):

        frame = signal[start:start + frame_length]

        spectrum = np.fft.fftshift(
            np.fft.fft(frame * stft_window)
        )

        stft_frames.append(np.abs(spectrum))

        time_bins.append(
            (start + frame_length / 2) / fs
        )

    stft_matrix = np.asarray(stft_frames).T

    stft_db = 20 * np.log10(
        stft_matrix / (np.max(stft_matrix) + 1e-12) + 1e-12
    )

    # Limit returned data size
    stft_db = np.clip(stft_db, -80, 0)

    stft_frequencies = np.fft.fftshift(
        np.fft.fftfreq(frame_length, d=1 / fs)
    )

    return {
        "project": "SPECTRA",
        "status": "success",
        "sampling_frequency": fs,
        "total_samples": len(signal),

        "fft": {
            "frequencies": fft_frequencies.tolist(),
            "magnitude": fft_magnitude.tolist(),
            "magnitude_db": fft_magnitude_db.tolist(),
            "detected_peaks": peaks
        },

        "spectrogram": {
            "method": "STFT",
            "frequencies": stft_frequencies.tolist(),
            "times": time_bins,
            "magnitude_db": stft_db.tolist(),
            "frame_length": frame_length,
            "hop_length": hop_length
        }
    }


# ==========================================
# NEW: SNR PERFORMANCE TEST
# ==========================================

@app.post("/snr_test")
def snr_test(data: SNRTestInput):

    reference_signal = validate_iq(
        data.i_samples,
        data.q_samples,
        minimum=2
    )

    if len(data.snr_levels) == 0:
        raise HTTPException(
            status_code=400,
            detail="Provide at least one SNR level"
        )

    if len(data.snr_levels) > 15:
        raise HTTPException(
            status_code=400,
            detail="Maximum 15 SNR levels are allowed"
        )

    levels = np.asarray(data.snr_levels, dtype=float)

    if not np.isfinite(levels).all():
        raise HTTPException(
            status_code=400,
            detail="SNR levels must be finite numbers"
        )

    if np.any(levels < -10) or np.any(levels > 40):
        raise HTTPException(
            status_code=400,
            detail="SNR levels must be between -10 and 40 dB"
        )

    true_modulation = None

    if data.true_modulation is not None:

        true_modulation = data.true_modulation.strip().upper()

        supported = [str(value).upper() for value in CLASSES]

        if true_modulation not in supported:
            raise HTTPException(
                status_code=400,
                detail={
                    "message": "Unsupported true modulation",
                    "supported_classes": list(CLASSES)
                }
            )

    signal_power = float(
        np.mean(np.abs(reference_signal) ** 2)
    )

    if signal_power <= 0:
        raise HTTPException(
            status_code=400,
            detail="Reference signal power must be greater than zero"
        )

    rng = np.random.default_rng(42)

    results = []

    for snr_db in levels:

        snr_linear = 10 ** (float(snr_db) / 10)

        noise_power = signal_power / snr_linear

        noise = np.sqrt(noise_power / 2) * (
            rng.standard_normal(len(reference_signal))
            + 1j * rng.standard_normal(len(reference_signal))
        )

        noisy_signal = reference_signal + noise

        features = extract_signal_features(noisy_signal)

        prediction_result = classify_features(features)

        predicted = prediction_result["predicted_modulation"]

        correct = None

        if true_modulation is not None:
            correct = predicted.upper() == true_modulation

        results.append({
            "snr_db": round(float(snr_db), 2),
            "predicted_modulation": predicted,
            "confidence": prediction_result["confidence"],
            "correct": correct
        })

    accuracy = None

    if true_modulation is not None:

        accuracy = round(
            sum(1 for item in results if item["correct"])
            / len(results) * 100,
            2
        )

    return {
        "project": "SPECTRA",
        "status": "success",
        "reference_signal_samples": len(reference_signal),
        "true_modulation": true_modulation,
        "reference_signal_assumption": (
            "Input I/Q samples are treated as a clean reference. "
            "Additional AWGN is added to simulate each requested SNR."
        ),
        "results": results,
        "correct_classification_rate": accuracy
    }


# ==========================================
# EXISTING: FFT SIGNAL GENERATION + ANALYSIS
# ==========================================

@app.post("/fft_analysis")
def fft_analysis(data: FFTInput):

    if data.sampling_frequency <= 0:
        raise HTTPException(
            status_code=400,
            detail="Sampling frequency must be positive"
        )

    if data.duration <= 0 or data.duration > 10:
        raise HTTPException(
            status_code=400,
            detail="Duration must be greater than 0 and at most 10 seconds"
        )

    if not np.isfinite([
        data.frequency_1,
        data.frequency_2,
        data.amplitude_1,
        data.amplitude_2,
        data.snr_db
    ]).all():
        raise HTTPException(
            status_code=400,
            detail="FFT parameters must be finite numbers"
        )

    if data.frequency_1 < 0 or data.frequency_2 < 0:
        raise HTTPException(
            status_code=400,
            detail="Frequencies cannot be negative"
        )

    nyquist_frequency = data.sampling_frequency / 2

    if (
        data.frequency_1 >= nyquist_frequency
        or data.frequency_2 >= nyquist_frequency
    ):
        raise HTTPException(
            status_code=400,
            detail="Frequencies must be below Nyquist frequency"
        )

    t = np.arange(
        0,
        data.duration,
        1 / data.sampling_frequency
    )

    if len(t) < 2:
        raise HTTPException(
            status_code=400,
            detail="Signal must contain at least 2 samples"
        )

    signal_1 = data.amplitude_1 * np.sin(
        2 * np.pi * data.frequency_1 * t
    )

    signal_2 = data.amplitude_2 * np.sin(
        2 * np.pi * data.frequency_2 * t
    )

    original_signal = signal_1 + signal_2

    signal_power = np.mean(original_signal ** 2)

    if signal_power <= 0:
        raise HTTPException(
            status_code=400,
            detail="Generated signal power must be greater than zero"
        )

    snr_linear = 10 ** (data.snr_db / 10)
    noise_power = signal_power / snr_linear

    noise = np.sqrt(noise_power) * np.random.randn(
        len(original_signal)
    )

    received_signal = original_signal + noise

    N = len(received_signal)

    fft_result = np.fft.fft(received_signal)

    frequencies = np.fft.fftfreq(
        N,
        d=1 / data.sampling_frequency
    )

    magnitude = np.abs(fft_result) / N

    positive_frequencies = frequencies[:N // 2]
    positive_magnitude = 2 * magnitude[:N // 2]

    peak_indices = np.argsort(
        positive_magnitude
    )[-5:][::-1]

    detected_peaks = []

    for index in peak_indices:
        detected_peaks.append({
            "frequency": round(
                float(positive_frequencies[index]),
                2
            ),
            "magnitude": round(
                float(positive_magnitude[index]),
                4
            )
        })

    return {
        "project": "SPECTRA",
        "status": "success",
        "sampling_frequency": data.sampling_frequency,
        "duration": data.duration,
        "total_samples": N,
        "snr_db": data.snr_db,
        "original_frequencies": [
            data.frequency_1,
            data.frequency_2
        ],
        "time": t.tolist(),
        "original_signal": original_signal.tolist(),
        "received_signal": received_signal.tolist(),
        "frequencies": positive_frequencies.tolist(),
        "magnitude": positive_magnitude.tolist(),
        "detected_peaks": detected_peaks
    }


# ==========================================
# EXISTING: DIGITAL SIGNAL GENERATION
# ==========================================

@app.post("/generate_signal")
def generate_signal(data: SignalGenerationInput):

    modulation = data.modulation.strip().upper()

    if modulation not in ["BPSK", "QPSK", "16-QAM"]:
        raise HTTPException(
            status_code=400,
            detail="Supported modulations: BPSK, QPSK, 16-QAM"
        )

    if data.num_symbols < 10 or data.num_symbols > 2000:
        raise HTTPException(
            status_code=400,
            detail="Number of symbols must be between 10 and 2000"
        )

    if (
        not np.isfinite(data.snr_db)
        or not -10 <= data.snr_db <= 40
    ):
        raise HTTPException(
            status_code=400,
            detail="SNR must be between -10 and 40 dB"
        )

    bits_per_symbol = {
        "BPSK": 1,
        "QPSK": 2,
        "16-QAM": 4
    }[modulation]

    total_bits = data.num_symbols * bits_per_symbol
    bits = np.random.randint(0, 2, total_bits)

    if modulation == "BPSK":

        symbols = (1 - 2 * bits).astype(complex)

    elif modulation == "QPSK":

        bit_pairs = bits.reshape(-1, 2)

        i_values = 1 - 2 * bit_pairs[:, 0]
        q_values = 1 - 2 * bit_pairs[:, 1]

        symbols = (
            i_values + 1j * q_values
        ) / np.sqrt(2)

    else:

        bit_groups = bits.reshape(-1, 4)

        def gray_level(b1, b2):

            if b1 == 0 and b2 == 0:
                return -3
            elif b1 == 0 and b2 == 1:
                return -1
            elif b1 == 1 and b2 == 1:
                return 1
            return 3

        i_values = np.array([
            gray_level(b[0], b[1])
            for b in bit_groups
        ])

        q_values = np.array([
            gray_level(b[2], b[3])
            for b in bit_groups
        ])

        symbols = (
            i_values + 1j * q_values
        ) / np.sqrt(10)

    signal_power = np.mean(np.abs(symbols) ** 2)
    snr_linear = 10 ** (data.snr_db / 10)
    noise_power = signal_power / snr_linear

    noise = np.sqrt(noise_power / 2) * (
        np.random.randn(len(symbols))
        + 1j * np.random.randn(len(symbols))
    )

    received_symbols = symbols + noise

    samples_per_symbol = 8

    transmitted_waveform = np.repeat(
        symbols, samples_per_symbol
    )

    received_waveform = np.repeat(
        received_symbols, samples_per_symbol
    )

    time = (
        np.arange(len(transmitted_waveform))
        / samples_per_symbol
    )

    return {
        "project": "SPECTRA",
        "status": "success",
        "modulation": modulation,
        "num_symbols": data.num_symbols,
        "total_bits": total_bits,
        "snr_db": data.snr_db,
        "samples_per_symbol": samples_per_symbol,
        "bits": bits.tolist(),
        "transmitted_i": symbols.real.tolist(),
        "transmitted_q": symbols.imag.tolist(),
        "received_i": received_symbols.real.tolist(),
        "received_q": received_symbols.imag.tolist(),
        "time": time.tolist(),
        "transmitted_waveform_i": transmitted_waveform.real.tolist(),
        "received_waveform_i": received_waveform.real.tolist(),
        "transmitted_waveform_q": transmitted_waveform.imag.tolist(),
        "received_waveform_q": received_waveform.imag.tolist()
    }