import React, { useEffect, useMemo, useRef, useState } from "react";
import "./App.css";

function pseudoRandom(seed) {
  const x = Math.sin(seed) * 10000;
  return x - Math.floor(x);
}

function normalLikeNoise(seed) {
  let sum = 0;
  for (let i = 0; i < 12; i++) sum += pseudoRandom(seed * 100 + i);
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

const MAX_HIDDEN_UNITS = 5;
const UNIT_COLORS = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c"];

const DATA_PATTERNS = [
  {
    id: "linear",
    label: "A：直線で分けられる",
    shortLabel: "直線",
    description: "1ユニットでもおおむね分けやすい基本例",
    recommendedUnits: 1,
    fn: (x1, x2) => x1 + x2 - 1.03,
  },
  {
    id: "corner",
    label: "B：右上だけ○",
    shortLabel: "右上",
    description: "2本以上の境界を組み合わせるイメージが見えやすい例",
    recommendedUnits: 2,
    fn: (x1, x2) => Math.min(x1 - 0.6, x2 - 0.6),
  },
  {
    id: "circle",
    label: "C：中央が○",
    shortLabel: "円形",
    description: "線形モデルでは苦手だが、MLPなら曲がった境界を作れる例",
    recommendedUnits: 4,
    fn: (x1, x2) => 0.24 - (x1 - 0.5) ** 2 - (x2 - 0.5) ** 2,
  },
  {
    id: "xor",
    label: "D：XOR型",
    shortLabel: "XOR",
    description: "1本の直線では分けられない、MLPらしさが出る典型例",
    recommendedUnits: 4,
    fn: (x1, x2) => ((x1 - 0.5) * (x2 - 0.5) < 0 ? 0.22 : -0.22),
  },
  {
    id: "waves",
    label: "E：波状境界",
    shortLabel: "波状",
    description: "ユニット数を増やすと複雑な境界に近づく例",
    recommendedUnits: 5,
    fn: (x1, x2) => x2 - (0.5 + 0.19 * Math.sin(4.5 * Math.PI * x1)),
  },
];

function makeDefaultParams() {
  return {
    outputBias: 0,
    units: Array.from({ length: MAX_HIDDEN_UNITS }, (_, j) => ({
      inputWeight1: 1.15 * Math.cos((j / MAX_HIDDEN_UNITS) * Math.PI * 2),
      inputWeight2: 1.15 * Math.sin((j / MAX_HIDDEN_UNITS) * Math.PI * 2),
      hiddenBias: j % 2 === 0 ? -0.35 : 0.35,
      outputWeight: j === 0 ? 1.2 : 0,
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
  if (Math.abs(next.outputBias) < 1e-9) next.outputBias = (pseudoRandom(seed * 71 + 1) - 0.5) * 0.8;
  for (let j = 0; j < hiddenUnitCount; j++) {
    if (Math.abs(next.units[j].inputWeight1) < 1e-6) next.units[j].inputWeight1 = (pseudoRandom(seed * 300 + j * 7 + 1) - 0.5) * 3;
    if (Math.abs(next.units[j].inputWeight2) < 1e-6) next.units[j].inputWeight2 = (pseudoRandom(seed * 300 + j * 7 + 2) - 0.5) * 3;
    if (Math.abs(next.units[j].outputWeight) < 1e-6) next.units[j].outputWeight = (pseudoRandom(seed * 300 + j * 7 + 3) - 0.5) * 1.2;
  }
  return next;
}

function gradientStep(data, currentParams, hiddenUnitCount, options = {}) {
  const learningRate = options.learningRate ?? 0.05;
  const l2 = options.l2 ?? 0.0004;
  const params = cloneParams(currentParams);
  const n = Math.max(data.length, 1);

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

    for (let j = 0; j < hiddenUnitCount; j++) {
      const unit = params.units[j];
      const h = Math.tanh(unit.inputWeight1 * point.x1 + unit.inputWeight2 * point.x2 + unit.hiddenBias);
      activations[j] = h;
      z += unit.outputWeight * h;
    }

    const p = sigmoid(z);
    const common = (p - point.y) / n;
    gradOutputBias += common;

    for (let j = 0; j < hiddenUnitCount; j++) {
      const unit = params.units[j];
      const h = activations[j];
      const tanhDerivative = 1 - h * h;
      gradUnits[j].outputWeight += common * h;
      gradUnits[j].inputWeight1 += common * unit.outputWeight * tanhDerivative * point.x1;
      gradUnits[j].inputWeight2 += common * unit.outputWeight * tanhDerivative * point.x2;
      gradUnits[j].hiddenBias += common * unit.outputWeight * tanhDerivative;
    }
  }

  params.outputBias = clamp(params.outputBias - learningRate * gradOutputBias, -9, 9);

  for (let j = 0; j < hiddenUnitCount; j++) {
    const unit = params.units[j];
    unit.inputWeight1 = clamp(unit.inputWeight1 - learningRate * (gradUnits[j].inputWeight1 + l2 * unit.inputWeight1), -12, 12);
    unit.inputWeight2 = clamp(unit.inputWeight2 - learningRate * (gradUnits[j].inputWeight2 + l2 * unit.inputWeight2), -12, 12);
    unit.hiddenBias = clamp(unit.hiddenBias - learningRate * gradUnits[j].hiddenBias, -12, 12);
    unit.outputWeight = clamp(unit.outputWeight - learningRate * (gradUnits[j].outputWeight + l2 * unit.outputWeight), -12, 12);
  }

  return params;
}

function trainMultipleSteps(data, currentParams, hiddenUnitCount, steps, options) {
  let next = currentParams;
  for (let i = 0; i < steps; i++) next = gradientStep(data, next, hiddenUnitCount, options);
  return next;
}

function RangeSlider({ label, value, min, max, step, onChange, disabled = false }) {
  const digits = step < 0.01 ? 3 : step < 0.1 ? 2 : step < 1 ? 1 : 0;
  return (
    <div className={`sliderBlock ${disabled ? "disabled" : ""}`}>
      <div className="sliderHeader">
        <label>{label}</label>
        <span>{formatNumber(value, digits)}</span>
      </div>
      <input
        type="range"
        value={value}
        min={min}
        max={max}
        step={step}
        disabled={disabled}
        onChange={(event) => onChange(Number(event.target.value))}
        onInput={(event) => onChange(Number(event.currentTarget.value))}
      />
    </div>
  );
}

function ParameterMiniBar({ value, min = -12, max = 12 }) {
  const zero = ((0 - min) / (max - min)) * 100;
  const pos = ((value - min) / (max - min)) * 100;
  const left = Math.min(zero, pos);
  const width = Math.abs(pos - zero);
  return (
    <div className="miniBar">
      <div className="miniBarZero" style={{ left: `${zero}%` }} />
      <div className="miniBarValue" style={{ left: `${left}%`, width: `${width}%` }} />
    </div>
  );
}

function Button({ children, onClick, variant = "primary", disabled = false, className = "" }) {
  return (
    <button type="button" className={`btn ${variant} ${className}`} onClick={onClick} disabled={disabled}>
      {children}
    </button>
  );
}

function SwitchRow({ label, checked, onChange }) {
  return (
    <label className="switchRow">
      <span>{label}</span>
      <input type="checkbox" checked={checked} onChange={(event) => onChange(event.target.checked)} />
    </label>
  );
}

function UnitCard({ unit, index, active, selected, onClick }) {
  return (
    <button type="button" className={`unitCard ${active ? "active" : "inactive"} ${selected ? "selected" : ""}`} onClick={onClick}>
      <div className="unitCardHeader">
        <span className="unitDot" style={{ backgroundColor: UNIT_COLORS[index] }} />
        <strong>Unit {index + 1}</strong>
        <em>{active ? "ON" : "OFF"}</em>
      </div>
      <div className="unitValues">
        <span>w₁={formatNumber(unit.inputWeight1, 1)}</span>
        <span>w₂={formatNumber(unit.inputWeight2, 1)}</span>
        <span>bₕ={formatNumber(unit.hiddenBias, 1)}</span>
        <span>wₒ={formatNumber(unit.outputWeight, 1)}</span>
      </div>
    </button>
  );
}

function probabilityFill(p) {
  if (p >= 0.5) {
    const opacity = 0.08 + Math.abs(p - 0.5) * 0.52;
    return { fill: "#4f46e5", opacity };
  }
  const opacity = 0.08 + Math.abs(p - 0.5) * 0.52;
  return { fill: "#e11d48", opacity };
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
  const [show3dSurface, setShow3dSurface] = useState(true);
  const [show3dPoints, setShow3dPoints] = useState(true);
  const [viewYaw, setViewYaw] = useState(42);
  const [viewPitch, setViewPitch] = useState(28);
  const [viewZoom, setViewZoom] = useState(1.05);
  const [isTraining, setIsTraining] = useState(false);
  const [trainingSteps, setTrainingSteps] = useState(0);
  const [bestLoss, setBestLoss] = useState(null);
  const [learningRate, setLearningRate] = useState(0.055);
  const [stepsPerFrame, setStepsPerFrame] = useState(24);
  const trainingStartedRef = useRef(false);

  const width = 640;
  const height = 520;
  const padding = 46;
  const plotSize = Math.min(width - padding * 2, height - padding * 2);
  const plotLeft = padding;
  const plotTop = padding;
  const surfaceWidth = 700;
  const surfaceHeight = 470;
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
    for (let i = 0; i < sampleSize; i++) {
      const x1 = pseudoRandom(dataSeed * 10000 + i * 11 + 1);
      const x2 = pseudoRandom(dataSeed * 10000 + i * 11 + 2);
      const margin = patternMargin(x1, x2);
      let y = margin >= 0 ? 1 : 0;
      if (pseudoRandom(dataSeed * 10000 + i * 11 + 3) < labelNoise) y = 1 - y;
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
        const trainable = trainingStartedRef.current ? prev : ensureTrainableParams(prev, hiddenUnitCount, dataSeed + trainingSteps + 1);
        trainingStartedRef.current = true;
        return trainMultipleSteps(data, trainable, hiddenUnitCount, stepsPerFrame, { learningRate });
      });
      setTrainingSteps((prev) => prev + stepsPerFrame);
      animationId = requestAnimationFrame(animate);
    };
    animationId = requestAnimationFrame(animate);
    return () => cancelAnimationFrame(animationId);
  }, [isTraining, data, hiddenUnitCount, learningRate, stepsPerFrame, dataSeed]);

  const metrics = useMemo(() => calculateMetrics(data, params, hiddenUnitCount), [data, params, hiddenUnitCount]);

  useEffect(() => {
    setBestLoss((prev) => (prev === null ? metrics.loss : Math.min(prev, metrics.loss)));
  }, [metrics.loss]);

  const boundaryCells = useMemo(() => {
    const cells = [];
    const grid = 54;
    const cellSize = plotSize / grid;
    for (let gy = 0; gy < grid; gy++) {
      for (let gx = 0; gx < grid; gx++) {
        const x1 = xMin + ((gx + 0.5) / grid) * (xMax - xMin);
        const x2 = yMax - ((gy + 0.5) / grid) * (yMax - yMin);
        const p = predictProb(params, x1, x2, hiddenUnitCount);
        cells.push({ gx, gy, p, cellSize, ...probabilityFill(p) });
      }
    }
    return cells;
  }, [params, hiddenUnitCount, plotSize, inputRangeMode]);

  const contourSegments = useMemo(() => {
    const segments = [];
    const grid = 62;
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

    for (let iy = 0; iy < grid; iy++) {
      for (let ix = 0; ix < grid; ix++) {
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
    const grid = 64;
    const values = Array.from({ length: grid + 1 }, (_, iy) =>
      Array.from({ length: grid + 1 }, (_, ix) => selectedPattern.fn(ix / grid, iy / grid))
    );

    function interp(ix1, iy1, v1, ix2, iy2, v2) {
      const t = Math.abs(v1 - v2) < 1e-9 ? 0.5 : Math.abs(v1) / (Math.abs(v1) + Math.abs(v2));
      return [xToSvg((ix1 + t * (ix2 - ix1)) / grid), yToSvg((iy1 + t * (iy2 - iy1)) / grid)];
    }

    for (let iy = 0; iy < grid; iy++) {
      for (let ix = 0; ix < grid; ix++) {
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

  const surface = useMemo(() => {
    const grid = 28;
    const yaw = (viewYaw * Math.PI) / 180;
    const pitch = (viewPitch * Math.PI) / 180;
    const cx = surfaceWidth / 2;
    const cy = surfaceHeight * 0.58;
    const scale = 86 * viewZoom;
    const zScale = 160 * viewZoom;

    function project(x, y, z) {
      const nx = ((x - xMin) / (xMax - xMin) - 0.5) * 4.1;
      const ny = ((y - yMin) / (yMax - yMin) - 0.5) * 4.1;
      const nz = z - 0.5;
      const rx = nx * Math.cos(yaw) - ny * Math.sin(yaw);
      const ry = nx * Math.sin(yaw) + ny * Math.cos(yaw);
      const sy = ry * Math.cos(pitch) - nz * 2.05 * Math.sin(pitch);
      return { x: cx + rx * scale, y: cy + sy * scale - nz * zScale, depth: ry + nz * 2 };
    }

    const points = Array.from({ length: grid + 1 }, (_, iy) =>
      Array.from({ length: grid + 1 }, (_, ix) => {
        const x1 = xMin + (ix / grid) * (xMax - xMin);
        const x2 = yMin + (iy / grid) * (yMax - yMin);
        const p = predictProb(params, x1, x2, hiddenUnitCount);
        return { x1, x2, p, projected: project(x1, x2, p) };
      })
    );

    const tiles = [];
    for (let iy = 0; iy < grid; iy++) {
      for (let ix = 0; ix < grid; ix++) {
        const a = points[iy][ix];
        const b = points[iy][ix + 1];
        const c = points[iy + 1][ix + 1];
        const d = points[iy + 1][ix];
        const pAvg = (a.p + b.p + c.p + d.p) / 4;
        const depth = (a.projected.depth + b.projected.depth + c.projected.depth + d.projected.depth) / 4;
        tiles.push({ a, b, c, d, p: pAvg, depth });
      }
    }
    tiles.sort((u, v) => u.depth - v.depth);

    const axis = [
      { key: "x", from: project(xMin, yMin, 0), to: project(xMax, yMin, 0), label: "x₁" },
      { key: "y", from: project(xMin, yMin, 0), to: project(xMin, yMax, 0), label: "x₂" },
      { key: "z", from: project(xMin, yMin, 0), to: project(xMin, yMin, 1), label: "p(○)" },
    ];

    const projectedData = data.map((point, i) => {
      const p = predictProb(params, point.x1, point.x2, hiddenUnitCount);
      return { ...point, p, projected: project(point.x1, point.x2, p), key: i };
    }).sort((a, b) => a.projected.depth - b.projected.depth);

    return { tiles, axis, projectedData };
  }, [params, hiddenUnitCount, inputRangeMode, viewYaw, viewPitch, viewZoom, data]);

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
    setShow3dSurface(true);
    setShow3dPoints(true);
    setViewYaw(42);
    setViewPitch(28);
    setViewZoom(1.05);
    setLearningRate(0.055);
    setStepsPerFrame(24);
    clearTrainingProgress();
  };

  const regenerateData = () => {
    stopTraining();
    setDataSeed((prev) => prev + 1);
    clearTrainingProgress();
  };

  const randomizeParams = () => {
    stopTraining();
    setParams(() => {
      const next = makeDefaultParams();
      next.outputBias = (pseudoRandom(dataSeed * 77 + trainingSteps + 1) - 0.5) * 2;
      for (let j = 0; j < MAX_HIDDEN_UNITS; j++) {
        next.units[j] = {
          inputWeight1: (pseudoRandom(dataSeed * 100 + trainingSteps + j * 5 + 1) - 0.5) * 7,
          inputWeight2: (pseudoRandom(dataSeed * 100 + trainingSteps + j * 5 + 2) - 0.5) * 7,
          hiddenBias: (pseudoRandom(dataSeed * 100 + trainingSteps + j * 5 + 3) - 0.5) * 6,
          outputWeight: (pseudoRandom(dataSeed * 100 + trainingSteps + j * 5 + 4) - 0.5) * 5,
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
  const axisTicks = inputRangeMode === "wide" ? [-2, -1, 0, 1, 2, 3] : [0, 0.2, 0.4, 0.6, 0.8, 1];
  const gridLines = [];
  for (const v of axisTicks) {
    gridLines.push(<line key={`gx-${v}`} x1={xToSvg(v)} y1={yToSvg(yMin)} x2={xToSvg(v)} y2={yToSvg(yMax)} className="gridLine" />);
    gridLines.push(<line key={`gy-${v}`} x1={xToSvg(xMin)} y1={yToSvg(v)} x2={xToSvg(xMax)} y2={yToSvg(v)} className="gridLine" />);
  }

  return (
    <div className="appShell">
      <div className="mainWrap">
        <header className="topHeader">
          <div>
            <h1>多層パーセプトロン 二値分類シミュレータ</h1>
            <p>中間層ユニットを組み合わせて、非線形な確率面と決定境界がどう変わるかを確認できます。</p>
          </div>
          <div className="legend">
            <span><i className="dot blue" />○</span>
            <span><i className="cross red" />×</span>
            <span><i className="lineBlack" />p=0.5</span>
            <span><i className={isTraining ? "dot pulse" : "dot gray"} />探索中: {isTraining ? "ON" : "OFF"}</span>
          </div>
        </header>

        <div className="layoutGrid">
          <div className="leftColumn">
            <section className="card plotCard">
              <div className="plotGrid">
                <svg viewBox={`0 0 ${width} ${height}`} className="plotSvg">
                  {showHeatmap && boundaryCells.map((cell, i) => (
                    <rect
                      key={`cell-${i}`}
                      x={plotLeft + cell.gx * cell.cellSize}
                      y={plotTop + cell.gy * cell.cellSize}
                      width={cell.cellSize + 0.5}
                      height={cell.cellSize + 0.5}
                      fill={cell.fill}
                      opacity={cell.opacity}
                    />
                  ))}

                  {gridLines}
                  <rect x={plotLeft} y={plotTop} width={plotSize} height={plotSize} fill="none" className="plotFrame" />

                  {axisTicks.map((v) => (
                    <React.Fragment key={`label-${v}`}>
                      <text x={xToSvg(v)} y={yToSvg(yMin) + 20} textAnchor="middle" className="axisLabel">{inputRangeMode === "wide" ? v : v.toFixed(1)}</text>
                      <text x={xToSvg(xMin) - 12} y={yToSvg(v) + 4} textAnchor="end" className="axisLabel">{inputRangeMode === "wide" ? v : v.toFixed(1)}</text>
                    </React.Fragment>
                  ))}
                  <text x={xToSvg(xMax) + 24} y={yToSvg(yMin) + 5} className="axisTitle">x₁</text>
                  <text x={xToSvg(xMin) - 8} y={yToSvg(yMax) - 18} className="axisTitle">x₂</text>

                  {showTrueBoundary && trueBoundarySegments.map((seg, i) => (
                    <line key={`true-seg-${i}`} x1={seg[0][0]} y1={seg[0][1]} x2={seg[1][0]} y2={seg[1][1]} className="trueBoundary" />
                  ))}

                  {contourSegments.map((seg, i) => (
                    <line key={`seg-${i}`} x1={seg[0][0]} y1={seg[0][1]} x2={seg[1][0]} y2={seg[1][1]} className="decisionBoundary" />
                  ))}

                  {data.map((point, index) => (
                    point.y === 1 ? (
                      <circle key={`data-${index}`} cx={xToSvg(point.x1)} cy={yToSvg(point.x2)} r="5" className="pointPositive" />
                    ) : (
                      <g key={`data-${index}`} opacity="0.9">
                        <line x1={xToSvg(point.x1) - 4.5} y1={yToSvg(point.x2) - 4.5} x2={xToSvg(point.x1) + 4.5} y2={yToSvg(point.x2) + 4.5} className="pointNegative" />
                        <line x1={xToSvg(point.x1) - 4.5} y1={yToSvg(point.x2) + 4.5} x2={xToSvg(point.x1) + 4.5} y2={yToSvg(point.x2) - 4.5} className="pointNegative" />
                      </g>
                    )
                  ))}
                </svg>

                <aside className="metricsPanel">
                  <div className="metricBox blueBox">
                    <div>正解率</div>
                    <strong>{(metrics.accuracy * 100).toFixed(1)}%</strong>
                  </div>
                  <div className="metricBox redBox">
                    <div>交差エントロピー</div>
                    <strong>{metrics.loss.toFixed(3)}</strong>
                  </div>
                  <div className="metricBox grayBox">
                    <div>最良Loss / 探索回数</div>
                    <strong>{bestLoss === null ? "—" : bestLoss.toFixed(3)} / {trainingSteps}</strong>
                  </div>
                  <div className="formulaBox">
                    <div>p(○)=σ(bₒ+Σwₒⱼ tanh(w₁ⱼx₁+w₂ⱼx₂+bₕⱼ))</div>
                    <div>ユニット数：{hiddenUnitCount} / パラメータ数：{parameterCount}</div>
                    <div>p=0.5 の曲線が決定境界</div>
                  </div>
                  <div className="switchGroup">
                    <SwitchRow label="確率の色分け" checked={showHeatmap} onChange={setShowHeatmap} />
                    <SwitchRow label="真の境界" checked={showTrueBoundary} onChange={setShowTrueBoundary} />
                  </div>
                </aside>
              </div>
            </section>

            <section className="card surfaceCard">
              <div className="surfaceHeader">
                <div>
                  <h2>3D確率面</h2>
                  <p>高さが p(○) を表します。黒い曲線付近が p=0.5 の境界です。</p>
                </div>
                <div className="surfaceToggles">
                  <SwitchRow label="面" checked={show3dSurface} onChange={setShow3dSurface} />
                  <SwitchRow label="点" checked={show3dPoints} onChange={setShow3dPoints} />
                </div>
              </div>

              <div className="surfaceGrid">
                <svg viewBox={`0 0 ${surfaceWidth} ${surfaceHeight}`} className="surfaceSvg">
                  <rect x="0" y="0" width={surfaceWidth} height={surfaceHeight} rx="18" className="surfaceBg" />
                  {surface.axis.map((axis) => (
                    <g key={axis.key}>
                      <line x1={axis.from.x} y1={axis.from.y} x2={axis.to.x} y2={axis.to.y} className="surfaceAxis" />
                      <text x={axis.to.x + 8} y={axis.to.y - 6} className="surfaceLabel">{axis.label}</text>
                    </g>
                  ))}
                  {show3dSurface && surface.tiles.map((tile, i) => {
                    const fillInfo = probabilityFill(tile.p);
                    const points = [tile.a, tile.b, tile.c, tile.d].map((p) => `${p.projected.x},${p.projected.y}`).join(" ");
                    return <polygon key={`tile-${i}`} points={points} fill={fillInfo.fill} opacity={fillInfo.opacity + 0.14} className="surfaceTile" />;
                  })}
                  {surface.tiles.filter((_, i) => i % 4 === 0).map((tile, i) => (
                    <polyline
                      key={`wire-${i}`}
                      points={[tile.a, tile.b, tile.c, tile.d, tile.a].map((p) => `${p.projected.x},${p.projected.y}`).join(" ")}
                      className="surfaceWire"
                    />
                  ))}
                  {show3dPoints && surface.projectedData.map((point) => (
                    point.y === 1 ? (
                      <circle key={`p3-${point.key}`} cx={point.projected.x} cy={point.projected.y} r="3.6" className="surfacePointPositive" />
                    ) : (
                      <g key={`p3-${point.key}`}>
                        <line x1={point.projected.x - 3.2} y1={point.projected.y - 3.2} x2={point.projected.x + 3.2} y2={point.projected.y + 3.2} className="surfacePointNegative" />
                        <line x1={point.projected.x - 3.2} y1={point.projected.y + 3.2} x2={point.projected.x + 3.2} y2={point.projected.y - 3.2} className="surfacePointNegative" />
                      </g>
                    )
                  ))}
                </svg>
                <div className="surfaceControls">
                  <RangeSlider label="左右回転" value={viewYaw} min={-180} max={180} step={1} onChange={setViewYaw} />
                  <RangeSlider label="上下角度" value={viewPitch} min={5} max={62} step={1} onChange={setViewPitch} />
                  <RangeSlider label="3D表示サイズ" value={viewZoom} min={0.75} max={1.55} step={0.01} onChange={setViewZoom} />
                </div>
              </div>
            </section>

            <section className="card dataPanel">
              <div className="datasetBlock">
                <div className="smallTitle">○×の分布</div>
                <div className="buttonGrid five">
                  {DATA_PATTERNS.map((pattern) => (
                    <Button key={pattern.id} variant={datasetId === pattern.id ? "primary" : "outline"} disabled={isTraining} onClick={() => handleDatasetChange(pattern.id)}>
                      {pattern.shortLabel}
                    </Button>
                  ))}
                </div>
                <p className="descriptionText">{selectedPattern.label}：{selectedPattern.description}</p>
              </div>
              <div className="rangeBlock">
                <div className="smallTitle">x₁・x₂の表示範囲</div>
                <div className="buttonGrid two">
                  <Button variant={inputRangeMode === "unit" ? "primary" : "outline"} onClick={() => setInputRangeMode("unit")}>0〜1</Button>
                  <Button variant={inputRangeMode === "wide" ? "primary" : "outline"} onClick={() => setInputRangeMode("wide")}>-2〜3</Button>
                </div>
              </div>
              <RangeSlider label="サンプルサイズ" value={sampleSize} min={40} max={260} step={10} disabled={isTraining} onChange={(v) => { stopTraining(); setSampleSize(v); clearTrainingProgress(); }} />
              <RangeSlider label="ラベル反転ノイズ" value={labelNoise} min={0} max={0.25} step={0.01} disabled={isTraining} onChange={(v) => { stopTraining(); setLabelNoise(v); clearTrainingProgress(); }} />
              <Button onClick={regenerateData} variant="outline" disabled={isTraining}>データ再生成</Button>
            </section>
          </div>

          <div className="rightColumn">
            <section className="card trainPanel">
              <div className="buttonGrid two">
                <Button onClick={() => setIsTraining((prev) => !prev)} variant={isTraining ? "danger" : "primary"}>
                  {isTraining ? "探索ストップ" : trainingSteps > 0 ? "探索再開" : "探索スタート"}
                </Button>
                <Button onClick={randomizeParams} variant="outline" disabled={isTraining}>ランダム初期値</Button>
              </div>
              <div className="buttonGrid two secondaryActions">
                <Button onClick={reset} variant="outline" disabled={isTraining}>リセット</Button>
                <Button onClick={() => { setViewYaw(42); setViewPitch(28); setViewZoom(1.05); }} variant="outline">3D表示を戻す</Button>
              </div>
              <div className="sliderTwoCols">
                <RangeSlider label="学習率" value={learningRate} min={0.002} max={0.18} step={0.002} onChange={setLearningRate} />
                <RangeSlider label="探索速度" value={stepsPerFrame} min={1} max={100} step={1} onChange={setStepsPerFrame} />
              </div>
            </section>

            <section className="card parameterSummary">
              <div className="summaryHeader">
                <div>
                  <h2>中間層ユニット</h2>
                  <p>各ユニットは tanh による曲げ要素です。</p>
                </div>
                <div className="paramCount">{parameterCount}</div>
              </div>
              <div className="buttonGrid five unitButtons">
                {[1, 2, 3, 4, 5].map((count) => (
                  <Button key={count} variant={hiddenUnitCount === count ? "primary" : "outline"} disabled={isTraining} onClick={() => handleHiddenUnitCountChange(count)}>
                    {count}個
                  </Button>
                ))}
              </div>
              <div className="unitGrid">
                {params.units.map((unit, index) => (
                  <UnitCard key={index} unit={unit} index={index} active={index < hiddenUnitCount} selected={selectedUnitIndex === index} onClick={() => setSelectedUnitIndex(Math.min(index, hiddenUnitCount - 1))} />
                ))}
              </div>
            </section>

            <section className="card slidersPanel">
              <h2>Unit {selectedUnitIndex + 1} を手動で編集</h2>
              <div className="selectedUnitBadge" style={{ borderColor: UNIT_COLORS[selectedUnitIndex] }}>
                <span style={{ backgroundColor: UNIT_COLORS[selectedUnitIndex] }} />
                {selectedUnitIndex < hiddenUnitCount ? "このユニットは有効です" : "このユニットは現在OFFです"}
              </div>
              <div className="sliderStack">
                <RangeSlider label="w₁：x₁から中間層への重み" value={selectedUnit.inputWeight1} min={-12} max={12} step={0.05} disabled={isTraining} onChange={(value) => updateSelectedUnit("inputWeight1", value)} />
                <RangeSlider label="w₂：x₂から中間層への重み" value={selectedUnit.inputWeight2} min={-12} max={12} step={0.05} disabled={isTraining} onChange={(value) => updateSelectedUnit("inputWeight2", value)} />
                <RangeSlider label="bₕ：中間層バイアス" value={selectedUnit.hiddenBias} min={-12} max={12} step={0.05} disabled={isTraining} onChange={(value) => updateSelectedUnit("hiddenBias", value)} />
                <RangeSlider label="wₒ：出力層への重み" value={selectedUnit.outputWeight} min={-12} max={12} step={0.05} disabled={isTraining} onChange={(value) => updateSelectedUnit("outputWeight", value)} />
              </div>
            </section>

            <section className="card slidersPanel outputPanel">
              <h2>出力層</h2>
              <RangeSlider label="bₒ：出力層バイアス" value={params.outputBias} min={-9} max={9} step={0.05} disabled={isTraining} onChange={updateOutputBias} />
              <ParameterMiniBar value={params.outputBias} min={-9} max={9} />
            </section>

            <section className="card memoPanel">
              <h2>見るポイント</h2>
              <ul>
                <li>ユニット数を増やすと、直線ではない決定境界を作りやすくなります。</li>
                <li>w₁・w₂・bₕは各ユニットが反応する場所や向きを変えます。</li>
                <li>wₒの符号を変えると、そのユニットが○側に働くか×側に働くかが変わります。</li>
                <li>3D確率面を見ると、MLPが「面を曲げて」分類している様子が見えます。</li>
              </ul>
            </section>
          </div>
        </div>
      </div>
    </div>
  );
}
