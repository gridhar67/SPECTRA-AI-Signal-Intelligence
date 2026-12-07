"use client";

import React, { useMemo, useState } from "react";

const API_URL = (
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

type Modulation = "BPSK" | "QPSK" | "16-QAM";

type SignalData = {
  i: number[];
  q: number[];
  modulation: Modulation;
  snr: number;
};

type PredictionResult = {
  prediction?: string;
  predicted_modulation?: string;
  modulation?: string;
  confidence?: number;
  probabilities?: Record<string, number>;
  [key: string]: unknown;
};

const FEATURE_IMPORTANCE = [
  { name: "phase_difference_std", value: 17.73 },
  { name: "amplitude_std", value: 12.36 },
  { name: "amplitude_mean", value: 11.74 },
  { name: "real_std", value: 11.35 },
  { name: "imag_std", value: 11.23 },
  { name: "power_std", value: 7.42 },
  { name: "imag_kurtosis", value: 5.40 },
  { name: "amplitude_kurtosis", value: 4.80 },
  { name: "real_kurtosis", value: 4.78 },
  { name: "power_mean", value: 4.53 },
  { name: "amplitude_skew", value: 3.66 },
  { name: "phase_difference_mean", value: 1.86 },
  { name: "spectral_entropy", value: 1.08 },
  { name: "fft_peak", value: 1.05 },
  { name: "phase_mean", value: 1.03 },
];

const NAVIGATION = [
  { name: "Dashboard", icon: "◈" },
  { name: "Signal Generation", icon: "〰" },
  { name: "FFT Analysis", icon: "▥" },
  { name: "AI Detection", icon: "◎" },
  { name: "Performance", icon: "▤" },
  { name: "Reports", icon: "▧" },
];

function gaussianRandom() {
  const u = Math.max(Math.random(), 0.000001);
  const v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function generateSignal(
  modulation: Modulation,
  snr: number
): SignalData {
  const count = 128;
  const i: number[] = [];
  const q: number[] = [];

  const noiseLevel = Math.sqrt(1 / Math.pow(10, snr / 10));

  for (let n = 0; n < count; n++) {
    let real = 0;
    let imag = 0;

    if (modulation === "BPSK") {
      real = Math.random() > 0.5 ? 1 : -1;
      imag = 0;
    } else if (modulation === "QPSK") {
      const angle =
        (Math.floor(Math.random() * 4) * Math.PI) / 2 +
        Math.PI / 4;
      real = Math.cos(angle);
      imag = Math.sin(angle);
    } else {
      const levels = [-3, -1, 1, 3];
      real = levels[Math.floor(Math.random() * 4)] / Math.sqrt(10);
      imag = levels[Math.floor(Math.random() * 4)] / Math.sqrt(10);
    }

    i.push(real + gaussianRandom() * noiseLevel * 0.35);
    q.push(imag + gaussianRandom() * noiseLevel * 0.35);
  }

  return { i, q, modulation, snr };
}

function getWavePath(values: number[], width = 700, height = 170) {
  if (!values.length) return "";

  const max = Math.max(...values.map(Math.abs), 0.1);
  const mid = height / 2;

  const round = (value: number) =>
    Number(value.toFixed(4));

  return values
    .map((value, index) => {
      const x = round(
        (index / Math.max(values.length - 1, 1)) * width
      );

      const y = round(
        mid - (value / max) * (height * 0.38)
      );

      return `${index === 0 ? "M" : "L"} ${x} ${y}`;
    })
    .join(" ");
}
function calculateSpectrum(
  iValues: number[],
  qValues: number[]
): number[] {
  const available = Math.min(iValues.length, qValues.length);

  if (available === 0) return [];

  // Find the largest power-of-two sample size
  let size = 1;

  while (size * 2 <= available) {
    size *= 2;
  }

  const real = new Float64Array(size);
  const imag = new Float64Array(size);

  // Load complex I + jQ signal
  for (let n = 0; n < size; n++) {
    real[n] = iValues[n];
    imag[n] = qValues[n];
  }

  // Bit-reversal permutation
  let j = 0;

  for (let i = 1; i < size; i++) {
    let bit = size >> 1;

    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }

    j ^= bit;

    if (i < j) {
      [real[i], real[j]] = [real[j], real[i]];
      [imag[i], imag[j]] = [imag[j], imag[i]];
    }
  }

  // Radix-2 Cooley-Tukey FFT
  for (let length = 2; length <= size; length *= 2) {
    const angle = (-2 * Math.PI) / length;

    const wLenReal = Math.cos(angle);
    const wLenImag = Math.sin(angle);

    for (let start = 0; start < size; start += length) {
      let wReal = 1;
      let wImag = 0;

      const half = length / 2;

      for (let k = 0; k < half; k++) {
        const even = start + k;
        const odd = even + half;

        const oddReal =
          real[odd] * wReal - imag[odd] * wImag;

        const oddImag =
          real[odd] * wImag + imag[odd] * wReal;

        const evenReal = real[even];
        const evenImag = imag[even];

        real[even] = evenReal + oddReal;
        imag[even] = evenImag + oddImag;

        real[odd] = evenReal - oddReal;
        imag[odd] = evenImag - oddImag;

        const nextWReal =
          wReal * wLenReal - wImag * wLenImag;

        wImag =
          wReal * wLenImag + wImag * wLenReal;

        wReal = nextWReal;
      }
    }
  }

  // Calculate normalized magnitude spectrum
  const magnitudes = Array.from(
    { length: size },
    (_, index) =>
      Math.sqrt(real[index] ** 2 + imag[index] ** 2) / size
  );

  // Center zero frequency using FFT shift
  return magnitudes.map(
    (_, index) => magnitudes[(index + size / 2) % size]
  );
}
function Panel({
  title,
  subtitle,
  children,
  className = "",
}: {
  title: string;
  subtitle?: string;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <section className={`panel ${className}`}>
      <div className="panel-heading">
        <div>
          <h3>{title}</h3>
          {subtitle && <p>{subtitle}</p>}
        </div>
        <span className="panel-dot" />
      </div>
      {children}
    </section>
  );
}

function StatCard({
  label,
  value,
  detail,
  icon,
}: {
  label: string;
  value: string;
  detail: string;
  icon: string;
}) {
  return (
    <div className="stat-card">
      <div className="stat-top">
        <span>{label}</span>
        <span className="stat-icon">{icon}</span>
      </div>
      <div className="stat-value">{value}</div>
      <div className="stat-detail">{detail}</div>
    </div>
  );
}

function Waveform({
  values,
  color,
  label,
}: {
  values: number[];
  color: string;
  label: string;
}) {
  const path = useMemo(() => getWavePath(values), [values]);

  return (
    <div className="wave-block">
      <div className="chart-label">
        <span>{label}</span>
        <span className="chart-live">● LIVE DATA</span>
      </div>

      <svg
        viewBox="0 0 700 170"
        className="chart-svg"
        preserveAspectRatio="none"
      >
        {[35, 75, 115, 155].map((y) => (
          <line
            key={y}
            x1={0}
            y1={y}
            x2={700}
            y2={y}
            className="grid-line"
          />
        ))}

        <path
          d={path}
          fill="none"
          stroke={color}
          strokeWidth={2.5}
          strokeLinejoin="round"
          strokeLinecap="round"
        />
      </svg>
    </div>
  );
}
function SpectrumChart({
  iValues,
  qValues,
}: {
  iValues: number[];
  qValues: number[];
}) {
  const spectrum = useMemo(
    () => calculateSpectrum(iValues, qValues),
    [iValues, qValues]
  );

  const maximum = Math.max(...spectrum, 0.001);

  return (
    <div className="spectrum-chart">
      {spectrum.map((value, index) => (
        <div className="spectrum-column" key={index}>
          <div
            className="spectrum-bar"
            style={{
              height: `${Math.max(
                (value / maximum) * 100,
                2
              )}%`,
            }}
          />
        </div>
      ))}
    </div>
  );
}
function ConstellationChart({ signal }: { signal: SignalData }) {
  const round = (value: number) =>
    Number(value.toFixed(4));

  return (
    <svg viewBox="0 0 320 280" className="constellation-svg">
      {[70, 140, 210].map((n) => (
        <React.Fragment key={n}>
          <line
            x1={n}
            y1={15}
            x2={n}
            y2={265}
            className="grid-line"
          />
          <line
            x1={20}
            y1={n}
            x2={300}
            y2={n}
            className="grid-line"
          />
        </React.Fragment>
      ))}

      <line
        x1={160}
        y1={10}
        x2={160}
        y2={270}
        className="axis-line"
      />

      <line
        x1={10}
        y1={140}
        x2={310}
        y2={140}
        className="axis-line"
      />

      {signal.i.map((real, index) => (
        <circle
          key={index}
          cx={round(160 + real * 75)}
          cy={round(140 - signal.q[index] * 75)}
          r={3}
          fill="#45e6ff"
          opacity={0.8}
        />
      ))}
    </svg>
  );
}

export default function Home() {
  const [activePage, setActivePage] = useState("Dashboard");
  const [modulation, setModulation] = useState<Modulation>("QPSK");
  const [snr, setSnr] = useState(12);
  const [signal, setSignal] = useState<SignalData>( {
  i: Array.from({ length: 128 }, (_, index) =>
    Math.sin((index * Math.PI) / 8)
  ),
  q: Array.from({ length: 128 }, (_, index) =>
    Math.cos((index * Math.PI) / 8)
  ),
  modulation: "QPSK",
  snr: 12,
});
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [apiStatus, setApiStatus] = useState<
    "checking" | "online" | "offline"
  >("checking");
  const [error, setError] = useState("");

  const predictedClass =
    result?.prediction ||
    result?.predicted_modulation ||
    result?.modulation ||
    "Awaiting analysis";

  const confidence = Number(result?.confidence ?? 0);
  const probabilities = result?.probabilities || {};

  const generateNewSignal = () => {
    const newSignal = generateSignal(modulation, snr);
    setSignal(newSignal);
    setResult(null);
    setError("");
  };

  const checkBackend = async () => {
    try {
      const response = await fetch(`${API_URL}/health`);
      if (!response.ok) throw new Error("Backend unavailable");
      setApiStatus("online");
    } catch {
      setApiStatus("offline");
    }
  };

  const runDetection = async () => {
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch(`${API_URL}/predict_signal`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          i_samples: signal.i,
          q_samples: signal.q,
        }),
      });

      if (!response.ok) {
        const message = await response.text();
        throw new Error(message || `API error: ${response.status}`);
      }

      const data = await response.json();
      setResult(data);
      setApiStatus("online");
    } catch (err) {
      setApiStatus("offline");
      setError(
        err instanceof Error
          ? err.message
          : "Unable to connect to SPECTRA API"
      );
    } finally {
      setLoading(false);
    }
  };

  const downloadReport = () => {
    window.print();
  };

  const refreshSignal = () => {
    const next = generateSignal(modulation, snr);
    setSignal(next);
    setResult(null);
  };

  // ==========================================
  // IMPROVED DASHBOARD
  // ==========================================
const renderDashboard = () => (
  <>
    {/* HERO SECTION */}
    <div className="hero dashboard-hero">
      <div className="hero-content">
        <div className="eyebrow">
          <span className="pulse-dot" />
          NEXT-GENERATION RF INTELLIGENCE
        </div>

        <h1>
          INTELLIGENCE
          <br />
          BEYOND <span>SIGNALS.</span>
        </h1>

        <p>
          SPECTRA is an AI-powered digital communication
          analysis platform designed to identify modulation
          schemes through advanced signal processing and
          machine learning.
        </p>

        <div className="hero-actions">
          <button
            className="primary-btn"
            onClick={() => setActivePage("Signal Generation")}
          >
            Start Signal Analysis <span>↗</span>
          </button>

          <button
            className="secondary-btn"
            onClick={() => setActivePage("AI Detection")}
          >
            Explore AI Engine
          </button>
        </div>

        <div className="dashboard-hero-meta">
          <span>AI-POWERED ANALYSIS</span>
          <span>DIGITAL COMMUNICATION</span>
          <span>REAL-TIME CLASSIFICATION</span>
        </div>
      </div>

      <div className="hero-visual">
        <div className="radar">
          <div className="radar-ring ring-one" />
          <div className="radar-ring ring-two" />
          <div className="radar-ring ring-three" />
          <div className="radar-cross horizontal" />
          <div className="radar-cross vertical" />
          <div className="radar-center">AI</div>
          <div className="radar-sweep" />
          <span className="radar-point point-one" />
          <span className="radar-point point-two" />
          <span className="radar-point point-three" />
        </div>

        <div className="floating-tag">
          SPECTRA INTELLIGENCE ENGINE
        </div>
      </div>
    </div>

    {/* PLATFORM STATISTICS */}
    <div className="dashboard-section-heading">
      <div>
        <span className="section-kicker">
          PLATFORM OVERVIEW
        </span>
        <h2>System Intelligence</h2>
        <p>
          Key specifications of the trained SPECTRA
          classification system.
        </p>
      </div>

      <span className="section-index">01 / OVERVIEW</span>
    </div>

    <div className="stats-grid">
      <StatCard
        label="MODEL ACCURACY"
        value="88.81%"
        detail="Random Forest test evaluation"
        icon="◎"
      />

      <StatCard
        label="DATASET SAMPLES"
        value="6,300"
        detail="Generated communication samples"
        icon="▦"
      />

      <StatCard
        label="SUPPORTED SCHEMES"
        value="03"
        detail="BPSK · QPSK · 16-QAM"
        icon="⌁"
      />

      <StatCard
        label="TEST SAMPLES"
        value="1,260"
        detail="Independent evaluation set"
        icon="◫"
      />
    </div>

    {/* MODULATION SUPPORT */}
    <div className="dashboard-section-heading">
      <div>
        <span className="section-kicker">
          COMMUNICATION CAPABILITIES
        </span>
        <h2>Supported Modulation Schemes</h2>
        <p>
          The AI model recognizes three digital modulation
          formats.
        </p>
      </div>

      <span className="section-index">02 / SCHEMES</span>
    </div>

    <div className="two-column">
      <Panel
        title="BPSK"
        subtitle="Binary Phase Shift Keying"
      >
        <div className="prediction-display">
          <div className="prediction-orbit">
            <span>B</span>
          </div>
          <div className="prediction-info">
            <span className="muted-label">
              MODULATION TYPE 01
            </span>
            <h2>2 Phase States</h2>
            <p>
              Digital information represented through
              two distinct carrier phase states.
            </p>
          </div>
        </div>
      </Panel>

      <Panel
        title="QPSK"
        subtitle="Quadrature Phase Shift Keying"
      >
        <div className="prediction-display">
          <div className="prediction-orbit">
            <span>Q</span>
          </div>
          <div className="prediction-info">
            <span className="muted-label">
              MODULATION TYPE 02
            </span>
            <h2>4 Phase States</h2>
            <p>
              Two bits per symbol using four distinct
              carrier phase positions.
            </p>
          </div>
        </div>
      </Panel>
    </div>

    <Panel
      title="16-QAM"
      subtitle="16-Level Quadrature Amplitude Modulation"
    >
      <div className="prediction-display">
        <div className="prediction-orbit">
          <span>16</span>
        </div>
        <div className="prediction-info">
          <span className="muted-label">
            MODULATION TYPE 03
          </span>
          <h2>16 Symbol States</h2>
          <p>
            Information encoded through combinations
            of amplitude and phase variations.
          </p>
        </div>
      </div>
    </Panel>

    {/* PROCESSING PIPELINE */}
    <div className="dashboard-section-heading">
      <div>
        <span className="section-kicker">
          SYSTEM ARCHITECTURE
        </span>
        <h2>How SPECTRA Works</h2>
        <p>
          A structured workflow from signal generation
          to intelligent modulation recognition.
        </p>
      </div>

      <span className="section-index">03 / PIPELINE</span>
    </div>

    <div className="two-column">
      <Panel
        title="01 — Signal Acquisition"
        subtitle="Communication signal generation"
      >
        <p>
          Generate digital communication signals with
          selectable modulation schemes and SNR levels.
        </p>
        <button
          className="secondary-btn"
          onClick={() => setActivePage("Signal Generation")}
        >
          Open Signal Generator →
        </button>
      </Panel>

      <Panel
        title="02 — Frequency Analysis"
        subtitle="Digital signal processing"
      >
        <p>
          Examine signal characteristics in the
          frequency domain using FFT analysis.
        </p>
        <button
          className="secondary-btn"
          onClick={() => setActivePage("FFT Analysis")}
        >
          Open FFT Analysis →
        </button>
      </Panel>

      <Panel
        title="03 — AI Classification"
        subtitle="Machine learning prediction"
      >
        <p>
          Extract signal features and classify the
          received signal using the trained Random
          Forest model.
        </p>
        <button
          className="secondary-btn"
          onClick={() => setActivePage("AI Detection")}
        >
          Open AI Detection →
        </button>
      </Panel>

      <Panel
        title="04 — Model Evaluation"
        subtitle="Classification performance"
      >
        <p>
          Review model evaluation metrics and
          classification performance.
        </p>
        <button
          className="secondary-btn"
          onClick={() => setActivePage("Performance")}
        >
          View Performance →
        </button>
      </Panel>
    </div>

    {/* BOTTOM SECTION */}
    <div className="dashboard-bottom-strip">
      <div>
        <span className="section-kicker">
          ENTER THE SPECTRA ENVIRONMENT
        </span>

        <h3>
          Turn Communication Signals Into Intelligence.
        </h3>

        <p>
          Start a new signal experiment and explore
          AI-based modulation classification.
        </p>
      </div>

      <button
        className="primary-btn"
        onClick={() => setActivePage("Signal Generation")}
      >
        Launch SPECTRA →
      </button>
    </div>
  </>
);
   
  // ==========================================
  // SIGNAL GENERATION
  // ==========================================

  const renderSignalGeneration = () => (
    <>
      <PageHeader
        eyebrow="SIGNAL LABORATORY"
        title="Signal Generation"
        description="Generate synthetic digital modulation signals for AI analysis."
      />

      <div className="two-column">
        <Panel title="Signal Configuration" subtitle="Configure your test signal">
          <label className="field-label">MODULATION TYPE</label>
          <div className="choice-grid">
            {(["BPSK", "QPSK", "16-QAM"] as Modulation[]).map((item) => (
              <button
                key={item}
                className={`choice-btn ${
                  modulation === item ? "selected" : ""
                }`}
                onClick={() => setModulation(item)}
              >
                {item}
              </button>
            ))}
          </div>

          <div className="field-row">
            <label className="field-label">SIGNAL TO NOISE RATIO</label>
            <strong className="cyan-text">{snr} dB</strong>
          </div>

          <input
            className="range-input"
            type="range"
            min="-4"
            max="20"
            step="4"
            value={snr}
            onChange={(event) => setSnr(Number(event.target.value))}
          />

          <div className="range-labels">
            <span>-4 dB</span>
            <span>20 dB</span>
          </div>

          <button className="primary-btn full-btn" onClick={generateNewSignal}>
            Generate New Signal ↗
          </button>
        </Panel>

        <Panel title="Signal Information" subtitle="Generated signal parameters">
          <div className="info-list">
            <InfoRow label="Modulation" value={signal.modulation} />
            <InfoRow label="SNR" value={`${signal.snr} dB`} />
            <InfoRow label="I Samples" value={`${signal.i.length}`} />
            <InfoRow label="Q Samples" value={`${signal.q.length}`} />
            <InfoRow label="Signal Type" value="Digital baseband" />
            <InfoRow label="Data Source" value="Synthetic generation" />
          </div>
        </Panel>
      </div>

      <Panel title="In-Phase Signal" subtitle="I-channel waveform">
        <Waveform values={signal.i} color="#42e8ff" label="I CHANNEL" />
      </Panel>

      <Panel title="Quadrature Signal" subtitle="Q-channel waveform">
        <Waveform values={signal.q} color="#a78bfa" label="Q CHANNEL" />
      </Panel>
    </>
  );

  // ==========================================
  // FFT ANALYSIS
  // ==========================================
const renderFFT = () => {
  const spectrum = calculateSpectrum(signal.i, signal.q);

  const maximum = Math.max(...spectrum, 0);
  const peakBin = spectrum.indexOf(maximum);

  const normalizedFrequency =
    spectrum.length > 0
      ? (peakBin - spectrum.length / 2) / spectrum.length
      : 0;

  const averagePower =
    signal.i.length > 0
      ? signal.i.reduce(
          (sum, value, index) =>
            sum + value ** 2 + signal.q[index] ** 2,
          0
        ) / signal.i.length
      : 0;

  return (
    <>
      <PageHeader
        eyebrow="ADVANCED DIGITAL SIGNAL PROCESSING"
        title="FFT Analysis"
        description="Explore the complex frequency-domain characteristics of your generated communication signal."
      />

      <div className="stats-grid">
        <StatCard
          label="FFT SAMPLES"
          value={String(signal.i.length)}
          detail="Complex signal samples"
          icon="∿"
        />

        <StatCard
          label="PEAK BIN"
          value={String(peakBin)}
          detail="Maximum spectral magnitude"
          icon="◉"
        />

        <StatCard
          label="PEAK FREQUENCY"
          value={normalizedFrequency.toFixed(3)}
          detail="Normalized cycles/sample"
          icon="⌁"
        />

        <StatCard
          label="AVERAGE POWER"
          value={averagePower.toFixed(3)}
          detail="Mean I/Q signal power"
          icon="◎"
        />
      </div>

      <Panel
        title="Complex Frequency Spectrum"
        subtitle="128-point Radix-2 FFT · I + jQ magnitude spectrum"
      >
        <SpectrumChart
          iValues={signal.i}
          qValues={signal.q}
        />

        <div className="chart-axis">
          <span>-0.5</span>
          <span>Normalized Frequency</span>
          <span>+0.5</span>
        </div>
      </Panel>

      <div className="two-column">
        <Panel
          title="I Channel"
          subtitle="In-phase time-domain signal"
        >
          <Waveform
            values={signal.i}
            color="#42e8ff"
            label="REAL"
          />
        </Panel>

        <Panel
          title="Q Channel"
          subtitle="Quadrature time-domain signal"
        >
          <Waveform
            values={signal.q}
            color="#a78bfa"
            label="IMAGINARY"
          />
        </Panel>
      </div>

      <Panel
        title="Constellation Analysis"
        subtitle="Complex plane representation of the received signal"
      >
        <ConstellationChart signal={signal} />
      </Panel>
    </>
  );
};
  // ==========================================
  // AI DETECTION
  // ==========================================

  const renderDetection = () => (
    <>
      <PageHeader
        eyebrow="MACHINE LEARNING ENGINE"
        title="AI Detection Lab"
        description="Send your generated I/Q samples to the trained Random Forest model."
      />

      <div className="two-column">
        <Panel title="Detection Input" subtitle="Current signal input">
          <div className="info-list">
            <InfoRow label="Modulation setting" value={signal.modulation} />
            <InfoRow label="SNR" value={`${signal.snr} dB`} />
            <InfoRow label="I samples" value={String(signal.i.length)} />
            <InfoRow label="Q samples" value={String(signal.q.length)} />
            <InfoRow
              label="Backend"
              value={
                apiStatus === "online"
                  ? "Connected"
                  : apiStatus === "offline"
                  ? "Offline"
                  : "Checking"
              }
            />
          </div>

          <button className="secondary-btn full-btn" onClick={refreshSignal}>
            ↻ Generate Different Signal
          </button>

          <button
            className="primary-btn full-btn"
            onClick={runDetection}
            disabled={loading}
          >
            {loading ? "Analyzing Signal..." : "Run AI Classification →"}
          </button>

          {error && <div className="error-message">{error}</div>}
        </Panel>

        <Panel title="Classification Result" subtitle="Model response from FastAPI">
          <div className="result-box">
            <span className="muted-label">DETECTED MODULATION</span>
            <h2>{predictedClass}</h2>
            <div className="result-confidence">
              {result ? `${confidence.toFixed(2)}%` : "—"}
            </div>
            <span className="muted-label">MODEL CONFIDENCE</span>
          </div>

          {result && (
            <div className="probability-list">
              {Object.entries(probabilities).map(([name, value]) => (
                <div key={name} className="probability-item">
                  <div className="probability-heading">
                    <span>{name}</span>
                    <strong>{Number(value).toFixed(2)}%</strong>
                  </div>
                  <div className="progress-track">
                    <div
                      className="progress-fill"
                      style={{
                        width: `${Math.min(Number(value), 100)}%`,
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>
          )}

          {!result && (
            <p className="empty-note">
              Run classification to display the model prediction and
              probability distribution.
            </p>
          )}
        </Panel>
      </div>

      <Panel title="Input Signal Visualization" subtitle="I/Q data sent to the AI model">
        <Waveform values={signal.i} color="#42e8ff" label="I CHANNEL" />
        <Waveform values={signal.q} color="#a78bfa" label="Q CHANNEL" />
      </Panel>
    </>
  );

  // ==========================================
  // PERFORMANCE
  // ==========================================

  const renderPerformance = () => (
    <>
      <PageHeader
        eyebrow="MODEL EVALUATION"
        title="Performance Analytics"
        description="Recorded evaluation information for the trained classification model."
      />

      <div className="stats-grid">
        <StatCard label="ACCURACY" value="88.81%" detail="Recorded test result" icon="◎" />
        <StatCard label="TRAINING SAMPLES" value="5,040" detail="80% dataset split" icon="▦" />
        <StatCard label="TEST SAMPLES" value="1,260" detail="20% dataset split" icon="▤" />
        <StatCard label="MODEL" value="RF" detail="Random Forest Classifier" icon="✳" />
      </div>

      <Panel title="Model Evaluation" subtitle="Recorded classification performance">
        <div className="performance-table">
          <div className="table-row table-header">
            <span>CLASS</span>
            <span>PRECISION</span>
            <span>RECALL</span>
            <span>SUPPORT</span>
          </div>

          <div className="table-row">
            <strong>BPSK</strong>
            <span>0.96</span>
            <span>0.93</span>
            <span>420</span>
          </div>

          <div className="table-row">
            <strong>QPSK</strong>
            <span>Recorded in evaluation</span>
            <span>—</span>
            <span>420</span>
          </div>

          <div className="table-row">
            <strong>16-QAM</strong>
            <span>Recorded in evaluation</span>
            <span>—</span>
            <span>420</span>
          </div>
        </div>

        <p className="table-note">
          Note: Only the BPSK precision and recall values shown above are
          explicitly available from the recorded evaluation. Other class
          metrics are not fabricated.
        </p>
      </Panel>

      <Panel title="Global Feature Importance" subtitle="Random Forest model feature contribution">
        <FeatureImportance />
      </Panel>
    </>
  );

  // ==========================================
  // REPORTS
  // ==========================================

  const renderReports = () => (
    <>
      <PageHeader
        eyebrow="SYSTEM DOCUMENTATION"
        title="Reports Center"
        description="View system information and print a project summary."
      />

      <Panel title="SPECTRA Project Report" subtitle="Current system overview">
        <div className="report-cover">
          <div className="report-logo">S</div>
          <div>
            <h2>SPECTRA</h2>
            <p>AI SIGNAL INTELLIGENCE PLATFORM</p>
          </div>
        </div>

        <div className="info-list">
          <InfoRow label="Project" value="Automatic Modulation Classification" />
          <InfoRow label="Model" value="Random Forest Classifier" />
          <InfoRow label="Modulation classes" value="BPSK, QPSK, 16-QAM" />
          <InfoRow label="Dataset size" value="6,300 samples" />
          <InfoRow label="Recorded accuracy" value="88.81%" />
          <InfoRow label="Signal processing" value="I/Q and FFT analysis" />
          <InfoRow label="Backend" value="FastAPI" />
          <InfoRow label="Frontend" value="Next.js / React" />
        </div>

        <button className="primary-btn full-btn" onClick={downloadReport}>
          Print / Save Report ↗
        </button>
      </Panel>
    </>
  );

  // ==========================================
  // MAIN LAYOUT
  // ==========================================

  return (
    <main className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-symbol">S</div>
          <div>
            <h2>SPECTRA</h2>
            <span>AI SIGNAL INTELLIGENCE</span>
          </div>
        </div>

        <div className="nav-section-label">WORKSPACE</div>

        <nav className="navigation">
          {NAVIGATION.map((item) => (
            <button
              key={item.name}
              className={`nav-item ${
                activePage === item.name ? "active" : ""
              }`}
              onClick={() => setActivePage(item.name)}
            >
              <span className="nav-icon">{item.icon}</span>
              <span>{item.name}</span>
              {activePage === item.name && <span className="nav-active-dot" />}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="system-card">
            <div className="system-card-heading">
              <span className="pulse-dot" />
              SYSTEM STATUS
            </div>

            <strong>
              {apiStatus === "online"
                ? "API Connected"
                : apiStatus === "offline"
                ? "API Offline"
                : "Checking API"}
            </strong>

            <span>FastAPI · Random Forest</span>

            <button onClick={checkBackend}>Check connection ↻</button>
          </div>

          <div className="sidebar-version">SPECTRA v3.0 · ECE PROJECT</div>
        </div>
      </aside>

      <section className="main-area">
        <header className="topbar">
          <div>
            <span className="breadcrumb">SPECTRA /</span>{" "}
            <strong>{activePage}</strong>
          </div>

          <div className="topbar-right">
            <span className="status-indicator">
              <span
                className={`status-dot ${
                  apiStatus === "online"
                    ? "online"
                    : apiStatus === "offline"
                    ? "offline"
                    : ""
                }`}
              />

              {apiStatus === "online"
                ? "API ONLINE"
                : apiStatus === "offline"
                ? "API OFFLINE"
                : "API CHECKING"}
            </span>

            <div className="avatar">AI</div>
          </div>
        </header>

        <div className="content-area">
          {activePage === "Dashboard" && renderDashboard()}
          {activePage === "Signal Generation" && renderSignalGeneration()}
          {activePage === "FFT Analysis" && renderFFT()}
          {activePage === "AI Detection" && renderDetection()}
          {activePage === "Performance" && renderPerformance()}
          {activePage === "Reports" && renderReports()}

          <footer className="footer">
            <span>SPECTRA AI SIGNAL INTELLIGENCE</span>
            <span>ENGINEERED FOR SIGNAL ANALYSIS · 2026</span>
          </footer>
        </div>
      </section>

      <style jsx global>{`
        @import url("https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Inter:wght@400;500;600;700;800;900&display=swap");

        :root {
          --bg: #070b16;
          --panel: rgba(15, 24, 43, 0.84);
          --border: rgba(124, 160, 205, 0.14);
          --text: #eaf3ff;
          --muted: #8292ad;
          --cyan: #42e8ff;
          --violet: #a78bfa;
        }

        * {
          box-sizing: border-box;
        }

        html,
        body {
          margin: 0;
          padding: 0;
          background: var(--bg);
          color: var(--text);
          font-family: Inter, Arial, sans-serif;
        }

        body {
          background-image:
            radial-gradient(ellipse at 70% 0%, rgba(29, 91, 151, .16), transparent 38%),
            radial-gradient(ellipse at 0% 50%, rgba(76, 45, 145, .10), transparent 35%);
          min-height: 100vh;
        }

        button,
        input {
          font: inherit;
        }

        button {
          cursor: pointer;
        }

        .app-shell {
          min-height: 100vh;
        }

        .sidebar {
          position: fixed;
          inset: 0 auto 0 0;
          width: 255px;
          padding: 28px 18px;
          background: rgba(7, 13, 27, .94);
          border-right: 1px solid var(--border);
          display: flex;
          flex-direction: column;
          z-index: 20;
          backdrop-filter: blur(20px);
        }

        .brand {
          display: flex;
          align-items: center;
          gap: 12px;
          padding: 0 8px 40px;
        }

        .brand-symbol {
          width: 43px;
          height: 43px;
          border-radius: 13px;
          display: grid;
          place-items: center;
          color: #07111e;
          font-size: 25px;
          font-weight: 900;
          background: linear-gradient(135deg, #42e8ff, #818cf8);
          box-shadow: 0 0 25px rgba(66, 232, 255, .28);
        }

        .brand h2 {
          font-size: 18px;
          letter-spacing: 3px;
          margin: 0 0 4px;
        }

        .brand span {
          color: var(--muted);
          font-size: 8px;
          letter-spacing: 1.4px;
        }

        .nav-section-label {
          color: #586984;
          font: 10px "DM Mono", monospace;
          letter-spacing: 2px;
          padding: 0 12px 14px;
        }

        .navigation {
          display: grid;
          gap: 7px;
        }

        .nav-item {
          display: flex;
          align-items: center;
          gap: 13px;
          width: 100%;
          border: 1px solid transparent;
          border-radius: 11px;
          padding: 13px 12px;
          color: #8999b3;
          background: transparent;
          text-align: left;
          font-size: 12px;
          transition: .25s;
        }

        .nav-item:hover {
          background: rgba(66, 232, 255, .06);
          color: white;
        }

        .nav-item.active {
          color: var(--cyan);
          background: linear-gradient(90deg, rgba(66,232,255,.12), rgba(66,232,255,.025));
          border-color: rgba(66,232,255,.17);
          box-shadow: inset 3px 0 var(--cyan);
        }

        .nav-icon {
          width: 20px;
          font-size: 19px;
          text-align: center;
        }

        .nav-active-dot {
          width: 6px;
          height: 6px;
          border-radius: 50%;
          background: var(--cyan);
          margin-left: auto;
        }

        .sidebar-bottom {
          margin-top: auto;
        }

        .system-card {
          padding: 15px;
          border: 1px solid var(--border);
          border-radius: 13px;
          background: rgba(20, 33, 55, .65);
        }

        .system-card-heading {
          color: #8a9bb6;
          font: 9px "DM Mono", monospace;
          letter-spacing: 1.5px;
          display: flex;
          gap: 8px;
          align-items: center;
        }

        .pulse-dot {
          width: 7px;
          height: 7px;
          background: #48e6a1;
          border-radius: 50%;
          box-shadow: 0 0 10px #48e6a1;
          display: inline-block;
        }

        .system-card strong {
          display: block;
          margin: 13px 0 4px;
          font-size: 13px;
        }

        .system-card > span {
          display: block;
          color: var(--muted);
          font-size: 10px;
        }

        .system-card button {
          color: var(--cyan);
          background: none;
          border: 0;
          padding: 12px 0 0;
          font-size: 10px;
        }

        .sidebar-version {
          color: #4e5d75;
          font: 9px "DM Mono", monospace;
          text-align: center;
          padding-top: 20px;
        }

        .main-area {
          margin-left: 255px;
          min-height: 100vh;
        }

        .topbar {
          height: 72px;
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 0 38px;
          border-bottom: 1px solid var(--border);
          background: rgba(7, 13, 27, .55);
          backdrop-filter: blur(18px);
          position: sticky;
          top: 0;
          z-index: 10;
        }

        .topbar strong {
          font-size: 12px;
        }

        .breadcrumb {
          color: #65758f;
          font-size: 11px;
        }

        .topbar-right {
          display: flex;
          gap: 20px;
          align-items: center;
        }

        .status-indicator {
          color: #9aabc2;
          font: 9px "DM Mono", monospace;
          letter-spacing: 1px;
          display: flex;
          gap: 8px;
          align-items: center;
        }

        .status-dot {
          width: 7px;
          height: 7px;
          border-radius: 50%;
          background: #e6b95a;
        }

        .status-dot.online {
          background: #48e6a1;
          box-shadow: 0 0 9px #48e6a1;
        }

        .status-dot.offline {
          background: #ff6d82;
          box-shadow: 0 0 9px #ff6d82;
        }

        .avatar {
          width: 33px;
          height: 33px;
          border-radius: 10px;
          display: grid;
          place-items: center;
          background: linear-gradient(135deg, #233c61, #4d3c80);
          color: #b8edff;
          font-size: 10px;
          font-weight: 800;
        }

        .content-area {
          max-width: 1500px;
          padding: 32px 38px 20px;
          margin: auto;
        }

        .hero {
          position: relative;
          min-height: 300px;
          padding: 40px;
          border: 1px solid rgba(66,232,255,.18);
          border-radius: 20px;
          overflow: hidden;
          display: flex;
          align-items: center;
          background:
            linear-gradient(110deg, rgba(15,31,54,.98), rgba(12,23,43,.92) 60%, rgba(28,27,65,.86)),
            radial-gradient(circle at 80% 50%, rgba(66,232,255,.12), transparent 40%);
          box-shadow: 0 20px 60px rgba(0,0,0,.16);
        }

        .hero::before {
          content: "";
          position: absolute;
          inset: 0;
          background-image:
            linear-gradient(rgba(91,143,190,.045) 1px, transparent 1px),
            linear-gradient(90deg, rgba(91,143,190,.045) 1px, transparent 1px);
          background-size: 34px 34px;
          mask-image: linear-gradient(90deg, black, transparent);
        }

        .hero-content {
          position: relative;
          z-index: 2;
          max-width: 600px;
        }

        .eyebrow {
          font: 9px "DM Mono", monospace;
          letter-spacing: 2px;
          color: var(--cyan);
          display: flex;
          gap: 10px;
          align-items: center;
        }

        .hero h1 {
          font-size: clamp(32px, 4.5vw, 55px);
          line-height: 1.12;
          letter-spacing: -2px;
          margin: 20px 0 12px;
          font-weight: 900;
        }

        .hero h1 span {
          color: var(--cyan);
          text-shadow: 0 0 30px rgba(66,232,255,.22);
        }

        .hero p {
          color: #9baec8;
          font-size: 12px;
          line-height: 1.8;
          max-width: 470px;
        }

        .hero-actions {
          display: flex;
          gap: 12px;
          margin-top: 25px;
          flex-wrap: wrap;
        }

        .primary-btn,
        .secondary-btn {
          border-radius: 9px;
          padding: 12px 17px;
          font-size: 11px;
          font-weight: 700;
          transition: .25s;
        }

        .primary-btn {
          border: 1px solid rgba(66,232,255,.55);
          color: #07131e;
          background: linear-gradient(110deg, #42e8ff, #8eeeff);
          box-shadow: 0 5px 22px rgba(66,232,255,.13);
        }

        .primary-btn:hover {
          transform: translateY(-2px);
          box-shadow: 0 8px 28px rgba(66,232,255,.25);
        }

        .primary-btn:disabled {
          opacity: .6;
          cursor: wait;
          transform: none;
        }

        .secondary-btn {
          border: 1px solid rgba(154,177,209,.25);
          background: rgba(255,255,255,.035);
          color: #d6e6fa;
        }

        .secondary-btn:hover {
          border-color: var(--cyan);
          color: var(--cyan);
        }

        .hero-visual {
          position: absolute;
          right: 8%;
          top: 50%;
          transform: translateY(-50%);
          width: 260px;
          height: 260px;
          display: grid;
          place-items: center;
        }

        .radar {
          position: relative;
          width: 230px;
          height: 230px;
          border-radius: 50%;
          border: 1px solid rgba(66,232,255,.2);
          overflow: hidden;
          background: radial-gradient(circle, rgba(66,232,255,.08), transparent 70%);
        }

        .radar-ring {
          position: absolute;
          border: 1px solid rgba(66,232,255,.2);
          border-radius: 50%;
          top: 50%;
          left: 50%;
          transform: translate(-50%,-50%);
        }

        .ring-one { width: 65px; height: 65px; }
        .ring-two { width: 130px; height: 130px; }
        .ring-three { width: 205px; height: 205px; }

        .radar-cross {
          position: absolute;
          background: rgba(66,232,255,.15);
        }

        .radar-cross.horizontal {
          width: 100%;
          height: 1px;
          top: 50%;
        }

        .radar-cross.vertical {
          height: 100%;
          width: 1px;
          left: 50%;
        }

        .radar-center {
          position: absolute;
          top: 50%;
          left: 50%;
          transform: translate(-50%,-50%);
          color: var(--cyan);
          font: 25px "DM Mono", monospace;
          text-shadow: 0 0 20px var(--cyan);
        }

        .radar-sweep {
          position: absolute;
          inset: 0;
          border-radius: 50%;
          background: conic-gradient(from 0deg, transparent 0deg, transparent 280deg, rgba(66,232,255,.22) 360deg);
          animation: rotate 6s linear infinite;
        }

        .radar-point {
          position: absolute;
          width: 6px;
          height: 6px;
          background: var(--cyan);
          border-radius: 50%;
          box-shadow: 0 0 12px var(--cyan);
        }

        .point-one { top: 25%; left: 68%; }
        .point-two { top: 65%; left: 25%; }
        .point-three { top: 75%; left: 75%; }

        .floating-tag {
          position: absolute;
          right: -20px;
          bottom: 12px;
          color: var(--cyan);
          background: #101f36;
          border: 1px solid var(--border);
          padding: 8px 12px;
          font: 8px "DM Mono", monospace;
          letter-spacing: 1px;
        }

        @keyframes rotate {
          to { transform: rotate(360deg); }
        }

        /* =====================================
           DASHBOARD UPGRADE
        ===================================== */

        .dashboard-hero {
          min-height: 340px;
          border-color: rgba(66,232,255,.26);
          background:
            radial-gradient(ellipse at 85% 50%, rgba(66,232,255,.12), transparent 42%),
            linear-gradient(115deg, #10213a, #101a34 65%, #1c1b42);
        }

        .dashboard-hero .hero-content {
          max-width: 650px;
        }

        .dashboard-hero .eyebrow {
          font-size: 10px;
          letter-spacing: 2.2px;
        }

        .dashboard-hero h1 {
          font-size: clamp(38px, 4.8vw, 61px);
          letter-spacing: -2.5px;
          line-height: 1.13;
        }

        .dashboard-hero p {
          font-size: 14px;
          line-height: 1.9;
          color: #b0bfd5;
          max-width: 530px;
        }

        .dashboard-hero .primary-btn,
        .dashboard-hero .secondary-btn {
          font-size: 12px;
          padding: 14px 19px;
        }

        .dashboard-hero-meta {
          display: flex;
          flex-wrap: wrap;
          gap: 17px;
          margin-top: 27px;
          color: #8199b7;
          font: 9px "DM Mono", monospace;
          letter-spacing: .6px;
        }

        .dashboard-section-heading {
          display: flex;
          justify-content: space-between;
          align-items: flex-end;
          gap: 15px;
          margin: 31px 2px 17px;
        }

        .section-kicker {
          display: block;
          color: #42e8ff;
          font: 10px "DM Mono", monospace;
          letter-spacing: 1.6px;
          margin-bottom: 8px;
        }

        .dashboard-section-heading h2 {
          color: #edf6ff;
          font-size: 21px;
          font-weight: 800;
          letter-spacing: -.6px;
          margin: 0;
        }

        .dashboard-section-heading p {
          color: #8d9fb9;
          font-size: 12px;
          line-height: 1.6;
          margin: 7px 0 0;
        }

        .section-index {
          color: #667b99;
          font: 10px "DM Mono", monospace;
          white-space: nowrap;
          padding-bottom: 4px;
        }

        .dashboard-hero + .dashboard-section-heading {
          margin-top: 32px;
        }

        .stats-grid .stat-card {
          padding: 21px;
          background: linear-gradient(145deg, rgba(24,42,68,.92), rgba(12,21,39,.94));
          border-color: rgba(116,163,207,.18);
          position: relative;
          overflow: hidden;
          transition: .25s;
        }

        .stats-grid .stat-card::after {
          content: "";
          position: absolute;
          left: 0;
          top: 0;
          width: 3px;
          height: 100%;
          background: linear-gradient(#42e8ff, #827cff);
          opacity: .7;
        }

        .stats-grid .stat-card:hover {
          transform: translateY(-3px);
          border-color: rgba(66,232,255,.42);
          box-shadow: 0 12px 35px rgba(66,232,255,.07);
        }

        .stats-grid .stat-top {
          font-size: 10px;
        }

        .stats-grid .stat-value {
          font-size: 30px;
          margin-top: 17px;
        }

        .stats-grid .stat-detail {
          font-size: 11px;
          line-height: 1.6;
        }

        .dashboard-section-heading + .two-column {
          margin-top: 0;
        }

        .dashboard-section-heading + .panel {
          margin-top: 0;
        }

        .dashboard-hero ~ .two-column .panel {
          background: linear-gradient(145deg, rgba(17,30,52,.96), rgba(12,20,37,.96));
        }

        .dashboard-hero ~ .two-column .panel-heading h3 {
          font-size: 15px;
        }

        .dashboard-hero ~ .two-column .panel-heading p {
          font-size: 11px;
        }

        .dashboard-hero ~ .two-column .chart-label {
          font-size: 10px;
        }

        .dashboard-bottom-strip {
          display: flex;
          justify-content: space-between;
          align-items: center;
          gap: 20px;
          padding: 24px;
          margin-top: 20px;
          border: 1px solid rgba(66,232,255,.2);
          border-radius: 15px;
          background:
            radial-gradient(circle at 90% 20%, rgba(66,232,255,.09), transparent 35%),
            rgba(17,30,52,.8);
        }

        .dashboard-bottom-strip h3 {
          font-size: 18px;
          margin: 0;
          color: #edf6ff;
        }

        .dashboard-bottom-strip p {
          font-size: 12px;
          line-height: 1.7;
          color: #91a4bf;
          margin: 8px 0 0;
        }

        .dashboard-bottom-strip .secondary-btn {
          white-space: nowrap;
        }

        /* =====================================
           COMMON COMPONENTS
        ===================================== */

        .stats-grid {
          display: grid;
          grid-template-columns: repeat(4, minmax(0,1fr));
          gap: 14px;
          margin: 20px 0;
        }

        .stat-card,
        .panel {
          background: var(--panel);
          border: 1px solid var(--border);
          border-radius: 14px;
          box-shadow: 0 12px 35px rgba(0,0,0,.12);
        }

        .stat-card {
          padding: 18px;
          transition: .25s;
        }

        .stat-card:hover,
        .panel:hover {
          border-color: rgba(66,232,255,.25);
        }

        .stat-top {
          display: flex;
          align-items: center;
          justify-content: space-between;
          color: #8d9db6;
          font: 9px "DM Mono", monospace;
          letter-spacing: 1px;
        }

        .stat-icon {
          font-size: 20px;
          color: var(--cyan);
        }

        .stat-value {
          font-size: 27px;
          font-weight: 800;
          letter-spacing: -1px;
          margin: 14px 0 5px;
        }

        .stat-detail {
          color: #7486a2;
          font-size: 10px;
        }

        .two-column {
          display: grid;
          grid-template-columns: repeat(2,minmax(0,1fr));
          gap: 16px;
          margin: 16px 0;
        }

        .panel {
          padding: 20px;
          margin: 16px 0;
          min-width: 0;
        }

        .two-column .panel {
          margin: 0;
        }

        .panel-heading {
          display: flex;
          justify-content: space-between;
          align-items: flex-start;
          margin-bottom: 20px;
        }

        .panel-heading h3 {
          margin: 0;
          font-size: 13px;
          letter-spacing: -.2px;
        }

        .panel-heading p {
          margin: 6px 0 0;
          color: #7f90aa;
          font-size: 10px;
        }

        .panel-dot {
          width: 7px;
          height: 7px;
          border-radius: 50%;
          background: var(--cyan);
          box-shadow: 0 0 10px var(--cyan);
          margin-top: 5px;
        }

        .wave-block {
          margin: 12px 0;
        }

        .chart-label {
          display: flex;
          justify-content: space-between;
          color: #a1b2ca;
          font: 9px "DM Mono", monospace;
          margin-bottom: 8px;
        }

        .chart-live {
          color: #50dda9;
        }

        .chart-svg {
          width: 100%;
          height: 105px;
          display: block;
          overflow: visible;
        }

        .grid-line {
          stroke: rgba(132,164,203,.13);
          stroke-width: 1;
        }

        .axis-line {
          stroke: rgba(132,164,203,.35);
          stroke-width: 1;
        }

        .signal-footer {
          display: flex;
          justify-content: space-between;
          gap: 8px;
          color: #8294ae;
          border-top: 1px solid var(--border);
          padding-top: 13px;
          margin-top: 8px;
          font: 10px "DM Mono", monospace;
        }

        .prediction-display {
          display: flex;
          align-items: center;
          gap: 20px;
          padding: 10px 0 22px;
        }

        .prediction-orbit {
          width: 78px;
          height: 78px;
          flex-shrink: 0;
          border-radius: 50%;
          display: grid;
          place-items: center;
          border: 1px solid rgba(66,232,255,.45);
          box-shadow: 0 0 30px rgba(66,232,255,.10), inset 0 0 20px rgba(66,232,255,.08);
          color: var(--cyan);
          font: 20px "DM Mono", monospace;
        }

        .muted-label {
          color: #71839f;
          font: 9px "DM Mono", monospace;
          letter-spacing: 1px;
        }

        .prediction-info h2 {
          color: var(--cyan);
          font-size: 25px;
          margin: 7px 0;
        }

        .prediction-info p {
          color: #8294ae;
          font-size: 10px;
          margin: 0;
          line-height: 1.6;
        }

        .confidence-row,
        .probability-heading {
          display: flex;
          justify-content: space-between;
          gap: 8px;
          color: #a9b9ce;
          font-size: 10px;
          margin: 8px 0;
        }

        .confidence-row strong,
        .probability-heading strong {
          color: var(--cyan);
        }

        .progress-track {
          height: 6px;
          border-radius: 20px;
          background: #202d42;
          overflow: hidden;
        }

        .progress-fill {
          height: 100%;
          border-radius: inherit;
          background: linear-gradient(90deg, #42e8ff, #8a8cff);
          transition: width .4s;
        }

        .full-btn {
          width: 100%;
          margin-top: 16px;
        }

        .spectrum-chart {
          height: 170px;
          display: flex;
          align-items: flex-end;
          gap: 3px;
          padding: 10px 3px 0;
          border-bottom: 1px solid rgba(132,164,203,.2);
        }

        .spectrum-column {
          flex: 1;
          height: 100%;
          display: flex;
          align-items: flex-end;
        }

        .spectrum-bar {
          width: 100%;
          min-height: 2px;
          border-radius: 3px 3px 0 0;
          background: linear-gradient(0deg, #2865a5, #42e8ff);
          box-shadow: 0 0 8px rgba(66,232,255,.15);
        }

        .chart-axis {
          display: flex;
          justify-content: space-between;
          color: #7386a0;
          font: 9px "DM Mono", monospace;
          padding-top: 10px;
        }

        .constellation-svg {
          display: block;
          width: 100%;
          max-height: 230px;
        }

        .feature-list {
          display: grid;
          gap: 12px;
        }

        .feature-row {
          display: grid;
          grid-template-columns: minmax(130px, 1.2fr) 3fr 50px;
          gap: 12px;
          align-items: center;
        }

        .feature-name {
          color: #a8b8ce;
          font: 9px "DM Mono", monospace;
          overflow-wrap: anywhere;
        }

        .feature-track {
          height: 7px;
          border-radius: 20px;
          background: #202d42;
          overflow: hidden;
        }

        .feature-bar {
          height: 100%;
          border-radius: 20px;
          background: linear-gradient(90deg, #5969dc, #42e8ff);
        }

        .feature-value {
          color: var(--cyan);
          font: 10px "DM Mono", monospace;
          text-align: right;
        }

        .page-header {
          margin: 10px 0 25px;
        }

        .page-header .eyebrow {
          margin-bottom: 12px;
        }

        .page-header h1 {
          font-size: 30px;
          margin: 0;
          letter-spacing: -1px;
        }

        .page-header p {
          color: #8496b1;
          font-size: 11px;
          margin-top: 9px;
        }

        .field-label {
          display: block;
          color: #8b9cb6;
          font: 9px "DM Mono", monospace;
          letter-spacing: 1px;
          margin: 15px 0 10px;
        }

        .choice-grid {
          display: grid;
          grid-template-columns: repeat(3,1fr);
          gap: 9px;
        }

        .choice-btn {
          padding: 13px 5px;
          background: #111e33;
          border: 1px solid var(--border);
          color: #a8b8ce;
          border-radius: 8px;
          font-size: 11px;
        }

        .choice-btn.selected {
          color: var(--cyan);
          border-color: var(--cyan);
          background: rgba(66,232,255,.09);
        }

        .field-row {
          display: flex;
          justify-content: space-between;
          align-items: center;
        }

        .cyan-text {
          color: var(--cyan);
          font: 12px "DM Mono", monospace;
        }

        .range-input {
          width: 100%;
          accent-color: #42e8ff;
          margin: 12px 0;
        }

        .range-labels {
          display: flex;
          justify-content: space-between;
          color: #70819c;
          font: 9px "DM Mono", monospace;
        }

        .info-list {
          display: grid;
        }

        .info-row {
          display: flex;
          justify-content: space-between;
          gap: 12px;
          padding: 14px 0;
          border-bottom: 1px solid rgba(124,160,205,.10);
          font-size: 10px;
        }

        .info-row span {
          color: #8092ad;
        }

        .info-row strong {
          color: #dceaff;
          text-align: right;
        }

        .result-box {
          text-align: center;
          padding: 23px 10px;
          border: 1px solid rgba(66,232,255,.16);
          border-radius: 12px;
          background: rgba(66,232,255,.035);
        }

        .result-box h2 {
          font-size: 29px;
          color: var(--cyan);
          margin: 13px 0 5px;
        }

        .result-confidence {
          font-size: 21px;
          font-weight: 800;
          margin: 15px 0 5px;
        }

        .probability-list {
          margin-top: 20px;
        }

        .probability-item {
          margin: 15px 0;
        }

        .empty-note {
          color: #8496b1;
          font-size: 10px;
          line-height: 1.7;
          margin-top: 18px;
        }

        .error-message {
          margin-top: 15px;
          color: #ff8b9b;
          font-size: 10px;
          line-height: 1.6;
          overflow-wrap: anywhere;
        }

        .performance-table {
          width: 100%;
        }

        .table-row {
          display: grid;
          grid-template-columns: 1fr 1.5fr 1.5fr 1fr;
          gap: 10px;
          padding: 15px 10px;
          border-bottom: 1px solid var(--border);
          font-size: 10px;
          color: #aabbd0;
        }

        .table-row strong {
          color: var(--cyan);
        }

        .table-header {
          color: #71839e;
          font: 9px "DM Mono", monospace;
        }

        .table-note {
          color: #8293ad;
          font-size: 10px;
          line-height: 1.7;
          margin-top: 15px;
        }

        .report-cover {
          display: flex;
          gap: 15px;
          align-items: center;
          padding: 20px;
          margin-bottom: 15px;
          border: 1px solid var(--border);
          border-radius: 12px;
          background: rgba(66,232,255,.035);
        }

        .report-logo {
          width: 52px;
          height: 52px;
          display: grid;
          place-items: center;
          border-radius: 14px;
          background: linear-gradient(135deg,#42e8ff,#818cf8);
          color: #07111e;
          font-size: 28px;
          font-weight: 900;
        }

        .report-cover h2 {
          margin: 0;
          letter-spacing: 3px;
        }

        .report-cover p {
          margin: 6px 0 0;
          color: #8395af;
          font: 9px "DM Mono", monospace;
          letter-spacing: 1px;
        }

        .footer {
          display: flex;
          justify-content: space-between;
          gap: 12px;
          color: #52627b;
          font: 8px "DM Mono", monospace;
          letter-spacing: 1px;
          padding: 24px 2px 8px;
        }

        /* =====================================
           RESPONSIVE DESIGN
        ===================================== */

        @media (max-width: 1100px) {
          .sidebar {
            width: 215px;
          }

          .main-area {
            margin-left: 215px;
          }

          .hero-visual {
            right: 2%;
            opacity: .65;
          }

          .stats-grid {
            grid-template-columns: repeat(2,minmax(0,1fr));
          }
        }

        @media (max-width: 760px) {
          .sidebar {
            position: relative;
            width: 100%;
            height: auto;
            padding: 15px;
            border-right: 0;
            border-bottom: 1px solid var(--border);
          }

          .brand {
            padding: 0 5px 15px;
          }

          .navigation {
            display: flex;
            overflow-x: auto;
            gap: 6px;
            padding-bottom: 3px;
          }

          .nav-item {
            width: auto;
            flex: 0 0 auto;
            padding: 10px;
            font-size: 10px;
          }

          .nav-icon {
            display: none;
          }

          .nav-active-dot {
            display: none;
          }

          .nav-section-label,
          .sidebar-bottom {
            display: none;
          }

          .main-area {
            margin-left: 0;
          }

          .topbar {
            height: 55px;
            padding: 0 17px;
          }

          .content-area {
            padding: 20px 14px;
          }

          .hero {
            min-height: 280px;
            padding: 25px 20px;
          }

          .hero-visual {
            right: -75px;
            opacity: .2;
          }

          .hero-content {
            max-width: 100%;
          }

          .hero h1 {
            font-size: 37px;
          }

          .stats-grid {
            grid-template-columns: repeat(2,minmax(0,1fr));
            gap: 9px;
          }

          .stat-card {
            padding: 13px;
          }

          .stat-value {
            font-size: 22px;
          }

          .two-column {
            grid-template-columns: 1fr;
          }

          .panel {
            padding: 16px;
          }

          .page-header h1 {
            font-size: 25px;
          }

          .feature-row {
            grid-template-columns: 115px 1fr 42px;
            gap: 7px;
          }

          .feature-name {
            font-size: 8px;
          }

          .footer {
            flex-direction: column;
          }

          /* Dashboard mobile improvements */

          .dashboard-hero {
            min-height: 340px;
            padding: 25px 19px;
          }

          .dashboard-hero h1 {
            font-size: 38px;
          }

          .dashboard-hero p {
            font-size: 13px;
          }

          .dashboard-hero-meta {
            gap: 9px;
            font-size: 8px;
          }

          .dashboard-section-heading {
            margin-top: 25px;
          }

          .dashboard-section-heading h2 {
            font-size: 19px;
          }

          .dashboard-section-heading p {
            font-size: 11px;
          }

          .stats-grid .stat-value {
            font-size: 23px;
          }

          .stats-grid .stat-top {
            font-size: 8px;
          }

          .stats-grid .stat-detail {
            font-size: 10px;
          }

          .dashboard-bottom-strip {
            align-items: flex-start;
            flex-direction: column;
            padding: 19px;
          }

          .dashboard-bottom-strip h3 {
            font-size: 16px;
          }
        }

        @media (max-width: 390px) {
          .stats-grid {
            grid-template-columns: 1fr 1fr;
          }

          .stat-value {
            font-size: 19px;
          }

          .status-indicator {
            font-size: 8px;
          }

          .hero h1 {
            font-size: 31px;
          }

          .table-row {
            font-size: 8px;
          }
        }

        @media print {
          .sidebar,
          .topbar,
          .hero-actions,
          button {
            display: none !important;
          }

          .main-area {
            margin: 0;
          }

          body {
            background: white;
            color: black;
          }

          .panel,
          .stat-card {
            break-inside: avoid;
            border: 1px solid #ccc;
          }

          .content-area {
            padding: 0;
          }
        }
      `}</style>
    </main>
  );
}

// ==========================================
// SHARED COMPONENTS
// ==========================================

function PageHeader({
  eyebrow,
  title,
  description,
}: {
  eyebrow: string;
  title: string;
  description: string;
}) {
  return (
    <div className="page-header">
      <div className="eyebrow">
        <span className="pulse-dot" />
        {eyebrow}
      </div>
      <h1>{title}</h1>
      <p>{description}</p>
    </div>
  );
}

function InfoRow({
  label,
  value,
}: {
  label: string;
  value: string;
}) {
  return (
    <div className="info-row">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function FeatureImportance() {
  return (
    <div className="feature-list">
      {FEATURE_IMPORTANCE.map((feature) => (
        <div className="feature-row" key={feature.name}>
          <span className="feature-name">{feature.name}</span>

          <div className="feature-track">
            <div
              className="feature-bar"
              style={{
                width: `${(feature.value / 20) * 100}%`,
              }}
            />
          </div>

          <span className="feature-value">
            {feature.value.toFixed(2)}%
          </span>
        </div>
      ))}
    </div>
  );
}