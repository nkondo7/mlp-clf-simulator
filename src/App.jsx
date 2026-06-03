import React, { useEffect, useMemo, useRef, useState } from "react";
import "./App.css";

function pseudoRandom(seed) {
  const x = Math.sin(seed) * 10000;
  return x - Math.floor(x);
}

function normalLikeNoise(seed) {
  let sum = 0;
  for (let i = 0; i < 12; i += 1) {
    sum += pseudoRandom(seed * 100 + i);
  }
  return sum - 6;
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function sigmoid(z) {
  if (z >= 0) {
    const e = Math.exp(-z);
    return 1 / (1 + e);
  }
  const e = Math.exp(z);
  return e / (1 + e);
}

function formatNumber(value, digits = 2) {
  return Number(value).toFixed(digits);
}

const MAX_HIDDEN_UNITS = 6;
const UNIT_COLORS = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2"];

const DATA_PATTERNS = [
  {
    id: "linear",
    label: "A：直線で分けられる",
    shortLabel: "直線",
    recommendedUnits: 1,
    fn: (x1, x2) => x1 + x2 - 1.03,
  },
  {
    id: "corner",
    label: "B：右上だけ○",
    shortLabel: "右上",
    recommendedUnits: 2,
    fn: (x1, x2) => Math.min(x1 - 0.6, x2 - 0.6),
  },
  {
    id: "circle",
    label: "C：中央が○",
    shortLabel: "円形",
    recommendedUnits: 4,
    fn: (x1, x2) => 0.24 - (x1 - 0.5) ** 2 - (x2 - 0.5) ** 2,
  },
  {
    id: "xor",
    label: "D：XOR型",
    shortLabel: "XOR",
    recommendedUnits: 4,
    fn: (x1, x2) => ((x1 - 0.5) * (x2 - 0.5) < 0 ? 0.22 : -0.22),
  },
  {
    id: "waves",
    label: "E：波状境界",
    shortLabel: "波状",
    recommendedUnits: 5,
    fn: (x1, x2) => x2 - (0.5 + 0.19 * Math.sin(4.5 * Math.PI * x1)),
  },
];

function makeDefaultParams() {
  return {
    outputBias: 0,
    units: Array.from({ length: MAX_HIDDEN_UNITS }, (_, j) => ({
      inputWeight1: 1.1 * Math.cos((j / MAX_HIDDEN_UNITS) * Math.PI * 2),
      inputWeight2: 1.1 * Math.sin((j / MAX_HIDDEN_UNITS) * Math.PI * 2),
      hiddenBias: j % 2 === 0 ? -0.4 : 0.4,
      outputWeight: 0,
    })),
  };
}

function cloneParams(params) {
  return {
    outputBias: params.outputBias,
    units: params.units.map((unit) => ({ ...unit })),
  };
}

function activeUnits(params, hiddenUnitCount) {
  return params.units.slice(0, hiddenUnitCount);
}

function predictLogit(params, x1, x2, hiddenUnitCount) {
  let z = params.outputBias;
  for (const unit of activeUnits(params, hiddenUnitCount)) {
    const h = Math.tanh(unit.inputWeight1 * x1 + unit.inputWeight2 * x2 + unit.hiddenBias);
    z += unit.outputWeight * h;
  }
  return z;
}

function predictProb(params, x1, x2, hiddenUnitCount) {
  return sigmoid(predictLogit(params, x1, x2, hiddenUnitCount));
}

function calculateMetrics(data, params, hiddenUnitCount) {
  if (data.length === 0) return { loss: 0, accuracy: 0 };

  let loss = 0;
  let correct = 0;
  const eps = 1e-7;

  for (const point of data) {
    const p = clamp(predictProb(params, point.x1, point.x2, hiddenUnitCount), eps, 1 - eps);
    loss += -(point.y * Math.log(p) + (1 - point.y) * Math.log(1 - p));
    if ((p >= 0.5 ? 1 : 0) === point.y) correct += 1;
  }

  return { loss: loss / data.length, accuracy: correct / data.length };
}

function ensureTrainableParams(params, hiddenUnitCount, seed = 1) {
  const next = cloneParams(params);

  if (Math.abs(next.outputBias) < 1e-9) {
    next.outputBias = (pseudoRandom(seed * 71 + 1) - 0.5) * 0.8;
  }

  for (let j = 0; j < hiddenUnitCount; j += 1) {
    if (Math.abs(next.units[j].inputWeight1) < 1e-6) {
      next.units[j].inputWeight1 = (pseudoRandom(seed * 300 + j * 7 + 1) - 0.5) * 3;
    }
    if (Math.abs(next.units[j].inputWeight2) < 1e-6) {
      next.units[j].inputWeight2 = (pseudoRandom(seed * 300 + j * 7 + 2) - 0.5) * 3;
    }
    if (Math.abs(next.units[j].outputWeight) < 1e-6) {
      next.units[j].outputWeight = (pseudoRandom(seed * 300 + j * 7 + 3) - 0.5) * 1.2;
    }
  }

  return next;
}

function gradientStep(data, currentParams, hiddenUnitCount, options = {}) {
  const learningRate = options.learningRate ?? 0.04;
  const l2 = options.l2 ?? 0.0004;
  const params = cloneParams(currentParams);
  const n = data.length;

  let gradOutputBias = 0;
  const gradUnits = Array.from({ length: hiddenUnitCount }, () => ({
    inputWeight1: 0,
    inputWeight2: 0,
    hiddenBias: 0,
    outputWeight: 0,
  }));

  for (const point of data) {
    const activations = [];
    let z = params.outputBias;

    for (let j = 0; j < hiddenUnitCount; j += 1) {
      const unit = params.units[j];
      const h = Math.tanh(unit.inputWeight1 * point.x1 + unit.inputWeight2 * point.x2 + unit.hiddenBias);
      activations[j] = h;
      z += unit.outputWeight * h;
    }

    const p = sigmoid(z);
    const common = (p - point.y) / n;
    gradOutputBias += common;

    for (let j = 0; j < hiddenUnitCount; j += 1) {
      const unit = params.units[j];
      const h = activations[j];
      const tanhDerivative = 1 - h * h;

      gradUnits[j].outputWeight += common * h;
      gradUnits[j].inputWeight1 += common * unit.outputWeight * tanhDerivative * point.x1;
      gradUnits[j].inputWeight2 += common * unit.outputWeight * tanhDerivative * point.x2;
      gradUnits[j].hiddenBias += common * unit.outputWeight * tanhDerivative;
    }
  }

  params.outputBias -= learningRate * gradOutputBias;
  params.outputBias = clamp(params.outputBias, -9, 9);

  for (let j = 0; j < hiddenUnitCount; j += 1) {
    const unit = params.units[j];

    unit.inputWeight1 -= learningRate * (gradUnits[j].inputWeight1 + l2 * unit.inputWeight1);
    unit.inputWeight2 -= learningRate * (gradUnits[j].inputWeight2 + l2 * unit.inputWeight2);
    unit.hiddenBias -= learningRate * gradUnits[j].hiddenBias;
    unit.outputWeight -= learningRate * (gradUnits[j].outputWeight + l2 * unit.outputWeight);

    unit.inputWeight1 = clamp(unit.inputWeight1, -12, 12);
    unit.inputWeight2 = clamp(unit.inputWeight2, -12, 12);
    unit.hiddenBias = clamp(unit.hiddenBias, -12, 12);
    unit.outputWeight = clamp(unit.outputWeight, -12, 12);
  }

  return params;
}

function trainMultipleSteps(data, currentParams, hiddenUnitCount, steps, options) {
  let next = currentParams;
  for (let i = 0; i < steps; i += 1) {
    next = gradientStep(data, next, hiddenUnitCount, options);
  }
  return next;
}

function CompactSlider({ label, value, min, max, step, onChange, disabled = false }) {
  return (
    <div className={`slider-block ${disabled ? "is-disabled" : ""}`}>
      <div className="slider-header">
        <label>{label}</label>
        <span>{formatNumber(value, step < 0.1 ? 2 : step < 1 ? 1 : 0)}</span>
      </div>
      <input
        type="range"
        value={value}
        min={min}
        max={max}
        step={step}
        disabled={disabled}
        onChange={(event) => onChange(Number(event.target.value))}
      />
    </div>
  );
}

function ToggleSwitch({ checked, onChange }) {
  return (
    <button
      type="button"
      className={`switch ${checked ? "on" : ""}`}
      onClick={() => onChange(!checked)}
      aria-pressed={checked}
    >
      <span />
    </button>
  );
}

function HiddenUnitButtons({ value, onChange, disabled }) {
  return (
    <div className="control-group">
      <div className="control-title">中間層のユニット数</div>
      <div className="unit-button-grid">
        {[1, 2, 3, 4, 5, 6].map((count) => (
          <button
            key={count}
            type="button"
            className={`small-button ${value === count ? "active" : ""}`}
            disabled={disabled}
            onClick={() => onChange(count)}
          >
            {count}個
          </button>
        ))}
      </div>
    </div>
  );
}

function DatasetButtons({ value, onChange, disabled }) {
  return (
    <div className="control-group">
      <div className="control-title">○×の分布</div>
      <div className="dataset-button-grid">
        {DATA_PATTERNS.map((pattern) => (
          <button
            key={pattern.id}
            type="button"
            className={`small-button ${value === pattern.id ? "active" : ""}`}
            disabled={disabled}
            onClick={() => onChange(pattern.id)}
            title={pattern.label}
          >
            {pattern.shortLabel}
          </button>
        ))}
      </div>
    </div>
  );
}

function ParameterMiniBar({ value, min = -12, max = 12 }) {
  const zero = ((0 - min) / (max - min)) * 100;
  const pos = ((value - min) / (max - min)) * 100;
  const left = Math.min(zero, pos);
  const width = Math.abs(pos - zero);

  return (
    <div className="mini-bar">
      <div className="mini-bar-zero" style={{ left: `${zero}%` }} />
      <div className="mini-bar-value" style={{ left: `${left}%`, width: `${width}%` }} />
    </div>
  );
}

function UnitSummary({ unit, index, active, selected, onClick }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={`unit-card ${selected ? "selected" : ""} ${active ? "" : "inactive"}`}
    >
      <div className="unit-card-header">
        <div className="unit-title">
          <span className="unit-dot" style={{ backgroundColor: UNIT_COLORS[index] }} />
          Unit {index + 1}
        </div>
        <div className="unit-state">{active ? "ON" : "OFF"}</div>
      </div>
      <div className="unit-values">
        <div>
          w<sub>1</sub>={formatNumber(unit.inputWeight1, 1)}
          <ParameterMiniBar value={unit.inputWeight1} />
        </div>
        <div>
          w<sub>2</sub>={formatNumber(unit.inputWeight2, 1)}
          <ParameterMiniBar value={unit.inputWeight2} />
        </div>
        <div>
          b<sub>h</sub>={formatNumber(unit.hiddenBias, 1)}
          <ParameterMiniBar value={unit.hiddenBias} />
        </div>
        <div>
          w<sub>out</sub>={formatNumber(unit.outputWeight, 1)}
          <ParameterMiniBar value={unit.outputWeight} />
        </div>
      </div>
    </button>
  );
}

export default function App() {
  const [hiddenUnitCount, setHiddenUnitCount] = useState(3);
  const [selectedUnitIndex, setSelectedUnitIndex] = useState(0);
  const [params, setParams] = useState(makeDefaultParams());
  const [sampleSize, setSampleSize] = useState(120);
  const [labelNoise, setLabelNoise] = useState(0.06);
  const [dataSeed, setDataSeed] = useState(1);
  const [inputRangeMode, setInputRangeMode] = useState("unit");
  const [datasetId, setDatasetId] = useState("xor");
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [showTrueBoundary, setShowTrueBoundary] = useState(false);
  const [isTraining, setIsTraining] = useState(false);
  const [trainingSteps, setTrainingSteps] = useState(0);
  const [bestLoss, setBestLoss] = useState(null);
  const [learningRate, setLearningRate] = useState(0.06);
  const [stepsPerFrame, setStepsPerFrame] = useState(25);
  const trainingStartedRef = useRef(false);

  const width = 640;
  const height = 520;
  const padding = 46;
  const plotSize = Math.min(width - padding * 2, height - padding * 2);
  const plotLeft = padding;
  const plotTop = padding;
  const selectedPattern = DATA_PATTERNS.find((pattern) => pattern.id === datasetId) ?? DATA_PATTERNS[0];

  const xMin = inputRangeMode === "wide" ? -2 : 0;
  const xMax = inputRangeMode === "wide" ? 3 : 1;
  const yMin = inputRangeMode === "wide" ? -2 : 0;
  const yMax = inputRangeMode === "wide" ? 3 : 1;

  const patternMargin = (x1, x2) => selectedPattern.fn(x1, x2);

  const xToSvg = (x) => plotLeft + ((x - xMin) / (xMax - xMin)) * plotSize;
  const yToSvg = (y) => plotTop + plotSize - ((y - yMin) / (yMax - yMin)) * plotSize;

  const data = useMemo(() => {
    const result = [];

    for (let i = 0; i < sampleSize; i += 1) {
      const x1 = pseudoRandom(dataSeed * 10000 + i * 11 + 1);
      const x2 = pseudoRandom(dataSeed * 10000 + i * 11 + 2);
      const margin = patternMargin(x1, x2);
      let y = margin >= 0 ? 1 : 0;

      if (pseudoRandom(dataSeed * 10000 + i * 11 + 3) < labelNoise) {
        y = 1 - y;
      }

      const jitterX = clamp(x1 + 0.003 * normalLikeNoise(dataSeed * 10000 + i * 11 + 4), 0, 1);
      const jitterY = clamp(x2 + 0.003 * normalLikeNoise(dataSeed * 10000 + i * 11 + 5), 0, 1);
      result.push({ x1: jitterX, x2: jitterY, y, trueY: margin >= 0 ? 1 : 0 });
    }

    return result;
  }, [sampleSize, labelNoise, dataSeed, selectedPattern]);

  useEffect(() => {
    if (!isTraining) return undefined;

    let animationId;
    const animate = () => {
      setParams((prev) => {
        const trainable = trainingStartedRef.current
          ? prev
          : ensureTrainableParams(prev, hiddenUnitCount, dataSeed + trainingSteps + 1);
        trainingStartedRef.current = true;
        return trainMultipleSteps(data, trainable, hiddenUnitCount, stepsPerFrame, { learningRate });
      });
      setTrainingSteps((prev) => prev + stepsPerFrame);
      animationId = requestAnimationFrame(animate);
    };

    animationId = requestAnimationFrame(animate);
    return () => cancelAnimationFrame(animationId);
  }, [isTraining, data, hiddenUnitCount, learningRate, stepsPerFrame, dataSeed, trainingSteps]);

  const metrics = useMemo(
    () => calculateMetrics(data, params, hiddenUnitCount),
    [data, params, hiddenUnitCount]
  );

  useEffect(() => {
    setBestLoss((prev) => (prev === null ? metrics.loss : Math.min(prev, metrics.loss)));
  }, [metrics.loss]);

  const boundaryCells = useMemo(() => {
    const cells = [];
    const grid = 54;
    const cellSize = plotSize / grid;

    for (let gy = 0; gy < grid; gy += 1) {
      for (let gx = 0; gx < grid; gx += 1) {
        const x1 = xMin + ((gx + 0.5) / grid) * (xMax - xMin);
        const x2 = yMax - ((gy + 0.5) / grid) * (yMax - yMin);
        const p = predictProb(params, x1, x2, hiddenUnitCount);
        const opacity = 0.08 + Math.abs(p - 0.5) * 0.45;
        cells.push({ gx, gy, p, opacity, cellSize });
      }
    }

    return cells;
  }, [params, hiddenUnitCount, plotSize, inputRangeMode]);

  const contourSegments = useMemo(() => {
    const segments = [];
    const grid = 58;
    const values = Array.from({ length: grid + 1 }, (_, iy) =>
      Array.from({ length: grid + 1 }, (_, ix) => {
        const x1 = xMin + (ix / grid) * (xMax - xMin);
        const x2 = yMin + (iy / grid) * (yMax - yMin);
        return predictProb(params, x1, x2, hiddenUnitCount) - 0.5;
      })
    );

    function interp(ix1, iy1, v1, ix2, iy2, v2) {
      const t = Math.abs(v1 - v2) < 1e-9 ? 0.5 : Math.abs(v1) / (Math.abs(v1) + Math.abs(v2));
      const x = xMin + ((ix1 + t * (ix2 - ix1)) / grid) * (xMax - xMin);
      const y = yMin + ((iy1 + t * (iy2 - iy1)) / grid) * (yMax - yMin);
      return [xToSvg(x), yToSvg(y)];
    }

    for (let iy = 0; iy < grid; iy += 1) {
      for (let ix = 0; ix < grid; ix += 1) {
        const v00 = values[iy][ix];
        const v10 = values[iy][ix + 1];
        const v11 = values[iy + 1][ix + 1];
        const v01 = values[iy + 1][ix];
        const points = [];

        if (v00 * v10 < 0) points.push(interp(ix, iy, v00, ix + 1, iy, v10));
        if (v10 * v11 < 0) points.push(interp(ix + 1, iy, v10, ix + 1, iy + 1, v11));
        if (v11 * v01 < 0) points.push(interp(ix + 1, iy + 1, v11, ix, iy + 1, v01));
        if (v01 * v00 < 0) points.push(interp(ix, iy + 1, v01, ix, iy, v00));

        if (points.length === 2) segments.push(points);
        if (points.length === 4) {
          segments.push([points[0], points[1]]);
          segments.push([points[2], points[3]]);
        }
      }
    }

    return segments;
  }, [params, hiddenUnitCount, inputRangeMode]);

  const trueBoundarySegments = useMemo(() => {
    const segments = [];
    const grid = 58;
    const values = Array.from({ length: grid + 1 }, (_, iy) =>
      Array.from({ length: grid + 1 }, (_, ix) => selectedPattern.fn(ix / grid, iy / grid))
    );

    function interp(ix1, iy1, v1, ix2, iy2, v2) {
      const t = Math.abs(v1 - v2) < 1e-9 ? 0.5 : Math.abs(v1) / (Math.abs(v1) + Math.abs(v2));
      return [
        xToSvg((ix1 + t * (ix2 - ix1)) / grid),
        yToSvg((iy1 + t * (iy2 - iy1)) / grid),
      ];
    }

    for (let iy = 0; iy < grid; iy += 1) {
      for (let ix = 0; ix < grid; ix += 1) {
        const v00 = values[iy][ix];
        const v10 = values[iy][ix + 1];
        const v11 = values[iy + 1][ix + 1];
        const v01 = values[iy + 1][ix];
        const points = [];

        if (v00 * v10 < 0) points.push(interp(ix, iy, v00, ix + 1, iy, v10));
        if (v10 * v11 < 0) points.push(interp(ix + 1, iy, v10, ix + 1, iy + 1, v11));
        if (v11 * v01 < 0) points.push(interp(ix + 1, iy + 1, v11, ix, iy + 1, v01));
        if (v01 * v00 < 0) points.push(interp(ix, iy + 1, v01, ix, iy, v00));

        if (points.length === 2) segments.push(points);
        if (points.length === 4) {
          segments.push([points[0], points[1]]);
          segments.push([points[2], points[3]]);
        }
      }
    }

    return segments;
  }, [selectedPattern, inputRangeMode]);

  const stopTraining = () => setIsTraining(false);

  const clearTrainingProgress = () => {
    setTrainingSteps(0);
    setBestLoss(null);
    trainingStartedRef.current = false;
  };

  const updateSelectedUnit = (key, value) => {
    stopTraining();
    clearTrainingProgress();
    setParams((prev) => {
      const next = cloneParams(prev);
      next.units[selectedUnitIndex][key] = value;
      return next;
    });
  };

  const updateOutputBias = (value) => {
    stopTraining();
    clearTrainingProgress();
    setParams((prev) => ({ ...prev, outputBias: value }));
  };

  const reset = () => {
    stopTraining();
    setHiddenUnitCount(3);
    setSelectedUnitIndex(0);
    setParams(makeDefaultParams());
    setSampleSize(120);
    setLabelNoise(0.06);
    setDataSeed(1);
    setDatasetId("xor");
    setInputRangeMode("unit");
    setShowHeatmap(true);
    setShowTrueBoundary(false);
    setLearningRate(0.06);
    setStepsPerFrame(25);
    clearTrainingProgress();
  };

  const regenerateData = () => {
    stopTraining();
    setDataSeed((prev) => prev + 1);
    clearTrainingProgress();
  };

  const randomizeParams = () => {
    stopTraining();
    setParams((prev) => {
      const next = cloneParams(prev);
      next.outputBias = (pseudoRandom(dataSeed * 77 + 1) - 0.5) * 2;

      for (let j = 0; j < MAX_HIDDEN_UNITS; j += 1) {
        next.units[j] = {
          inputWeight1: (pseudoRandom(dataSeed * 100 + j * 5 + 1) - 0.5) * 7,
          inputWeight2: (pseudoRandom(dataSeed * 100 + j * 5 + 2) - 0.5) * 7,
          hiddenBias: (pseudoRandom(dataSeed * 100 + j * 5 + 3) - 0.5) * 6,
          outputWeight: (pseudoRandom(dataSeed * 100 + j * 5 + 4) - 0.5) * 5,
        };
      }

      return next;
    });
    clearTrainingProgress();
  };

  const handleHiddenUnitCountChange = (count) => {
    stopTraining();
    setHiddenUnitCount(count);
    setSelectedUnitIndex((prev) => Math.min(prev, count - 1));
    clearTrainingProgress();
  };

  const handleDatasetChange = (id) => {
    stopTraining();
    const nextPattern = DATA_PATTERNS.find((pattern) => pattern.id === id) ?? DATA_PATTERNS[0];
    setDatasetId(id);
    setHiddenUnitCount(nextPattern.recommendedUnits);
    setSelectedUnitIndex(0);
    clearTrainingProgress();
  };

  const selectedUnit = params.units[selectedUnitIndex];
  const parameterCount = 4 * hiddenUnitCount + 1;
  const formula = `p(○)=σ(${formatNumber(params.outputBias, 2)} + Σ w_out,j tanh(w_1,j x_1 + w_2,j x_2 + b_h,j))`;
  const axisTicks = inputRangeMode === "wide" ? [-2, -1, 0, 1, 2, 3] : [0, 0.2, 0.4, 0.6, 0.8, 1];

  const gridLines = [];
  for (const v of axisTicks) {
    gridLines.push(
      <line
        key={`gx-${v}`}
        x1={xToSvg(v)}
        y1={yToSvg(yMin)}
        x2={xToSvg(v)}
        y2={yToSvg(yMax)}
        className="grid-line"
      />
    );
    gridLines.push(
      <line
        key={`gy-${v}`}
        x1={xToSvg(xMin)}
        y1={yToSvg(v)}
        x2={xToSvg(xMax)}
        y2={yToSvg(v)}
        className="grid-line"
      />
    );
  }

  return (
    <div className="app-shell">
      <div className="app-container">
        <header className="app-header">
          <div>
            <h1>MLP二値分類パラメータ・シミュレータ</h1>
          </div>
          <div className="legend">
            <div><span className="legend-dot circle" />○</div>
            <div><span className="legend-dot cross" />×</div>
            <div><span className="legend-line" />決定境界</div>
            <div><span className="legend-dot training" />探索中: {isTraining ? "ON" : "OFF"}</div>
          </div>
        </header>

        <main className="main-grid">
          <section className="left-column">
            <div className="card plot-card">
              <div className="plot-layout">
                <svg viewBox={`0 0 ${width} ${height}`} className="plot-svg">
                  {showHeatmap && boundaryCells.map((cell, i) => (
                    <rect
                      key={`cell-${i}`}
                      x={plotLeft + cell.gx * cell.cellSize}
                      y={plotTop + cell.gy * cell.cellSize}
                      width={cell.cellSize + 0.5}
                      height={cell.cellSize + 0.5}
                      fill={cell.p >= 0.5 ? "#4f46e5" : "#e11d48"}
                      opacity={cell.opacity}
                    />
                  ))}

                  {gridLines}
                  <rect x={plotLeft} y={plotTop} width={plotSize} height={plotSize} fill="none" className="plot-border" />

                  {axisTicks.map((v) => (
                    <React.Fragment key={`label-${v}`}>
                      <text x={xToSvg(v)} y={yToSvg(yMin) + 20} textAnchor="middle" className="tick-label">
                        {inputRangeMode === "wide" ? v : v.toFixed(1)}
                      </text>
                      <text x={xToSvg(xMin) - 12} y={yToSvg(v) + 4} textAnchor="end" className="tick-label">
                        {inputRangeMode === "wide" ? v : v.toFixed(1)}
                      </text>
                    </React.Fragment>
                  ))}

                  <text x={xToSvg(xMax) + 24} y={yToSvg(yMin) + 5} className="axis-label">x₁</text>
                  <text x={xToSvg(xMin) - 8} y={yToSvg(yMax) - 18} className="axis-label">x₂</text>

                  {showTrueBoundary && trueBoundarySegments.map((seg, i) => (
                    <line
                      key={`true-seg-${i}`}
                      x1={seg[0][0]}
                      y1={seg[0][1]}
                      x2={seg[1][0]}
                      y2={seg[1][1]}
                      className="true-boundary"
                    />
                  ))}

                  {contourSegments.map((seg, i) => (
                    <line
                      key={`seg-${i}`}
                      x1={seg[0][0]}
                      y1={seg[0][1]}
                      x2={seg[1][0]}
                      y2={seg[1][1]}
                      className="decision-boundary"
                    />
                  ))}

                  {data.map((point, index) => (
                    point.y === 1 ? (
                      <circle
                        key={`data-${index}`}
                        cx={xToSvg(point.x1)}
                        cy={yToSvg(point.x2)}
                        r="5"
                        className="circle-point"
                      />
                    ) : (
                      <g key={`data-${index}`} className="cross-point">
                        <line
                          x1={xToSvg(point.x1) - 4.5}
                          y1={yToSvg(point.x2) - 4.5}
                          x2={xToSvg(point.x1) + 4.5}
                          y2={yToSvg(point.x2) + 4.5}
                        />
                        <line
                          x1={xToSvg(point.x1) - 4.5}
                          y1={yToSvg(point.x2) + 4.5}
                          x2={xToSvg(point.x1) + 4.5}
                          y2={yToSvg(point.x2) - 4.5}
                        />
                      </g>
                    )
                  ))}
                </svg>

                <aside className="metrics-panel">
                  <div className="metric metric-blue">
                    <div>正解率</div>
                    <strong>{(metrics.accuracy * 100).toFixed(1)}%</strong>
                  </div>
                  <div className="metric metric-red">
                    <div>交差エントロピー</div>
                    <strong>{metrics.loss.toFixed(3)}</strong>
                  </div>
                  <div className="metric metric-gray">
                    <div>最良Loss / 探索回数</div>
                    <strong>{bestLoss === null ? "—" : bestLoss.toFixed(3)} / {trainingSteps}</strong>
                  </div>
                  <div className="formula-box">{formula}</div>
                  <div className="switch-box">
                    <label>
                      確率の色分け
                      <ToggleSwitch checked={showHeatmap} onChange={setShowHeatmap} />
                    </label>
                    <label>
                      真の境界
                      <ToggleSwitch checked={showTrueBoundary} onChange={setShowTrueBoundary} />
                    </label>
                  </div>
                </aside>
              </div>
            </div>

            <div className="card data-card">
              <DatasetButtons value={datasetId} onChange={handleDatasetChange} disabled={isTraining} />
              <div className="range-and-size">
                <div className="control-group">
                  <div className="control-title">x₁・x₂の表示範囲</div>
                  <div className="range-buttons">
                    <button
                      type="button"
                      className={`small-button ${inputRangeMode === "unit" ? "active" : ""}`}
                      onClick={() => setInputRangeMode("unit")}
                    >
                      0〜1
                    </button>
                    <button
                      type="button"
                      className={`small-button ${inputRangeMode === "wide" ? "active" : ""}`}
                      onClick={() => setInputRangeMode("wide")}
                    >
                      -2〜3
                    </button>
                  </div>
                </div>
                <CompactSlider
                  label="サンプルサイズ"
                  value={sampleSize}
                  min={40}
                  max={300}
                  step={10}
                  disabled={isTraining}
                  onChange={(v) => {
                    stopTraining();
                    setSampleSize(v);
                    clearTrainingProgress();
                  }}
                />
              </div>
              <CompactSlider
                label="ラベル反転ノイズ"
                value={labelNoise}
                min={0}
                max={0.25}
                step={0.01}
                disabled={isTraining}
                onChange={(v) => {
                  stopTraining();
                  setLabelNoise(v);
                  clearTrainingProgress();
                }}
              />
              <button type="button" className="secondary-button" onClick={regenerateData} disabled={isTraining}>
                ↻ データ再生成
              </button>
            </div>
          </section>

          <section className="right-column">
            <div className="card train-card">
              <div className="two-buttons">
                <button
                  type="button"
                  className={`primary-button ${isTraining ? "danger" : ""}`}
                  onClick={() => setIsTraining((prev) => !prev)}
                >
                  {isTraining ? "⏸ 探索ストップ" : trainingSteps > 0 ? "▶ 探索再開" : "▶ 探索スタート"}
                </button>
                <button type="button" className="secondary-button" onClick={randomizeParams} disabled={isTraining}>
                  ⤨ ランダム初期値
                </button>
              </div>
              <div className="two-sliders">
                <CompactSlider label="学習率" value={learningRate} min={0.002} max={0.18} step={0.002} onChange={setLearningRate} />
                <CompactSlider label="探索速度" value={stepsPerFrame} min={1} max={100} step={1} onChange={setStepsPerFrame} />
              </div>
            </div>

            <div className="card units-card">
              <div className="units-top">
                <HiddenUnitButtons value={hiddenUnitCount} onChange={handleHiddenUnitCountChange} disabled={isTraining} />
                <div className="param-count">
                  <div>パラメータ数</div>
                  <strong>{parameterCount}</strong>
                </div>
              </div>

              <div className="unit-summary-grid">
                {params.units.map((unit, index) => (
                  <UnitSummary
                    key={index}
                    unit={unit}
                    index={index}
                    active={index < hiddenUnitCount}
                    selected={selectedUnitIndex === index}
                    onClick={() => setSelectedUnitIndex(Math.min(index, hiddenUnitCount - 1))}
                  />
                ))}
              </div>
            </div>

            <div className="card edit-card">
              <div className="edit-header">
                <strong>Unit {selectedUnitIndex + 1} を編集</strong>
                <span className="unit-dot large" style={{ backgroundColor: UNIT_COLORS[selectedUnitIndex] }} />
              </div>
              <div className="edit-slider-grid">
                <CompactSlider
                  label="w₁"
                  value={selectedUnit.inputWeight1}
                  min={-12}
                  max={12}
                  step={0.05}
                  disabled={isTraining}
                  onChange={(value) => updateSelectedUnit("inputWeight1", value)}
                />
                <CompactSlider
                  label="w₂"
                  value={selectedUnit.inputWeight2}
                  min={-12}
                  max={12}
                  step={0.05}
                  disabled={isTraining}
                  onChange={(value) => updateSelectedUnit("inputWeight2", value)}
                />
                <CompactSlider
                  label="b_h"
                  value={selectedUnit.hiddenBias}
                  min={-12}
                  max={12}
                  step={0.05}
                  disabled={isTraining}
                  onChange={(value) => updateSelectedUnit("hiddenBias", value)}
                />
                <CompactSlider
                  label="w_out"
                  value={selectedUnit.outputWeight}
                  min={-12}
                  max={12}
                  step={0.05}
                  disabled={isTraining}
                  onChange={(value) => updateSelectedUnit("outputWeight", value)}
                />
                <div className="wide-slider">
                  <CompactSlider
                    label="b_out"
                    value={params.outputBias}
                    min={-9}
                    max={9}
                    step={0.05}
                    disabled={isTraining}
                    onChange={updateOutputBias}
                  />
                </div>
              </div>
            </div>

            <div className="reset-row">
              <button type="button" className="secondary-button" onClick={reset}>
                ↺ 初期値
              </button>
            </div>
          </section>
        </main>
      </div>
    </div>
  );
}
