const svg = document.getElementById("networkSvg");
const inferenceBtn = document.getElementById("inferenceBtn");
const trainBtn = document.getElementById("trainBtn");
const inferOneBtn = document.getElementById("inferOneBtn");
const trainOneBtn = document.getElementById("trainOneBtn");
const inferLayerBtn = document.getElementById("inferLayerBtn");
const trainLayerBtn = document.getElementById("trainLayerBtn");
const resetBtn = document.getElementById("resetBtn");
const stopBtn = document.getElementById("stopBtn");
const epochInput = document.getElementById("epochInput");
const speedSelect = document.getElementById("speedSelect");
const learningRateSelect = document.getElementById("learningRateSelect");
const datasetSelect = document.getElementById("datasetSelect");
const dataAmountSelect = document.getElementById("dataAmountSelect");
const testSplitSelect = document.getElementById("testSplitSelect");

const epochMetric = document.getElementById("epochMetric");
const dataSplitMetric = document.getElementById("dataSplitMetric");
const targetBadge = document.getElementById("targetBadge");
const decisionBadge = document.getElementById("decisionBadge");
const graphBadges = document.getElementById("graphBadges");
const graphProgress = document.getElementById("graphProgress");
const simulationStage = svg?.closest(".simulation-stage") ?? null;
const overlayEpochProgress = document.getElementById("overlayEpochProgress");
const overlaySampleProgress = document.getElementById("overlaySampleProgress");
const overlayStepRow = document.getElementById("overlayStepRow");
const overlayStepProgress = document.getElementById("overlayStepProgress");
const inferCorrectMetric = document.getElementById("inferCorrectMetric");
const inferAccuracyMetric = document.getElementById("inferAccuracyMetric");
const inferPrecisionMetric = document.getElementById("inferPrecisionMetric");
const inferRecallMetric = document.getElementById("inferRecallMetric");
const inferF1Metric = document.getElementById("inferF1Metric");
const inferLabelOne = document.getElementById("inferLabelOne");
const inferLabelTwo = document.getElementById("inferLabelTwo");
const inferLabelThree = document.getElementById("inferLabelThree");
const inferLabelFour = document.getElementById("inferLabelFour");
const inferLabelFive = document.getElementById("inferLabelFive");
const inferRowFive = document.getElementById("inferRowFive");
const resetInferenceBtn = document.getElementById("resetInferenceBtn");
const resultsCollapseBtn = document.getElementById("resultsCollapseBtn");
const resultsSectionBody = document.getElementById("resultsSectionBody");
const confusionMatrixCard = document.getElementById("confusionMatrixCard");
const confusionMatrixTable = document.getElementById("confusionMatrixTable");
const confusionMatrixEmpty = document.getElementById("confusionMatrixEmpty");
const weightsDock = document.getElementById("weightsDock");
const architectureDock = document.getElementById("architectureDock");
const accuracyLossDock = document.getElementById("accuracyLossDock");
const advancedControls = document.getElementById("advancedControls");
const weightsScroll = document.getElementById("weightsScroll");
const weightsToggleBtn = document.getElementById("weightsToggleBtn");
const architectureToggleBtn = document.getElementById("architectureToggleBtn");
const accuracyLossToggleBtn = document.getElementById("accuracyLossToggleBtn");
const advancedToggleBtn = document.getElementById("advancedToggleBtn");
const runStatusMetric = document.getElementById("runStatusMetric");
const runStatusCard = document.getElementById("runStatusCard");
const runStatusTooltip = document.getElementById("runStatusTooltip");
const inputHoverCard = document.getElementById("inputHoverCard");
const hoverFeatureName = document.getElementById("hoverFeatureName");
const hoverRowOne = document.getElementById("hoverRowOne");
const hoverRowTwo = document.getElementById("hoverRowTwo");
const hoverRowThree = document.getElementById("hoverRowThree");
const hoverRowFour = document.getElementById("hoverRowFour");
const hoverLabelOne = document.getElementById("hoverLabelOne");
const hoverLabelTwo = document.getElementById("hoverLabelTwo");
const hoverLabelThree = document.getElementById("hoverLabelThree");
const hoverLabelFour = document.getElementById("hoverLabelFour");
const hoverValueOne = document.getElementById("hoverValueOne");
const hoverValueTwo = document.getElementById("hoverValueTwo");
const hoverValueThree = document.getElementById("hoverValueThree");
const hoverValueFour = document.getElementById("hoverValueFour");
const accuracyCanvas = document.getElementById("accuracyCanvas");
const accuracyChartTooltip = document.getElementById("accuracyChartTooltip");
const accuracyCurrentMetric = document.getElementById("accuracyCurrentMetric");
const lossCurrentMetric = document.getElementById("accuracyAvgMetric");
const hiddenLayerCountInput = document.getElementById("hiddenLayerCountInput");
const hiddenLayerSizesEl = document.getElementById("hiddenLayerSizes");
const hiddenLayerActivationsEl = document.getElementById("hiddenLayerActivations");
const outputActivationChips = document.getElementById("outputActivationChips");
const outputActivationNote = document.getElementById("outputActivationNote");

const BASE_INPUT_NODE_COUNT = 5;
const BASE_OUTPUT_NODE_COUNT = 1;
const MAX_HIDDEN_LAYERS = 5;
const MIN_HIDDEN_NODES = 1;
const MAX_HIDDEN_NODES = 8;
const DEFAULT_HIDDEN_NODES = 6;
const DEFAULT_HIDDEN_LAYER_SIZES = [DEFAULT_HIDDEN_NODES];
const ACTIVATION_OPTIONS = [
  { value: "relu", label: "ReLU" },
  { value: "tanh", label: "Tanh" },
  { value: "sigmoid", label: "Sigmoid" },
  { value: "linear", label: "Linear" },
  { value: "softmax", label: "Softmax" },
];
const DEFAULT_HIDDEN_ACTIVATION = "relu";
const OUTPUT_ACTIVATION_OPTIONS = [
  { value: "relu", label: "ReLU" },
  { value: "tanh", label: "Tanh" },
  { value: "sigmoid", label: "Sigmoid" },
  { value: "softmax", label: "Softmax" },
  { value: "linear", label: "Linear" },
];
const DEFAULT_OUTPUT_ACTIVATION = "sigmoid";
const TASK_TYPE_BINARY = "binary_classification";
const TASK_TYPE_MULTICLASS = "multiclass_classification";
const TASK_TYPE_REGRESSION = "regression";
const DEFAULT_LOAN_INPUT_LABELS = ["Credit History", "Marital Status", "Education", "Income", "Loan Amount"];
const nodeRadius = 24;

const DEFAULT_DATASET_ID = "loan_current";
const DATA_AMOUNT_OPTIONS = [10, 100, 500, 1000, "max"];
const TEST_SPLIT_OPTIONS = [5, 10, 20, 50, 75];
const DEFAULT_DATA_AMOUNT = 500;
const DEFAULT_TEST_SPLIT_PCT = 20;
const MAX_EPOCH_COUNT = 10000;
const DATASET_CONFIGS = {
  loan_current: {
    label: "Loan Approval",
    taskType: TASK_TYPE_BINARY,
    dataFiles: {
      train: "data/loan/train.csv",
      test: "data/loan/test.csv",
    },
    inputLabels: DEFAULT_LOAN_INPUT_LABELS,
    outputSize: 1,
    defaultOutputActivation: "sigmoid",
    classLabels: ["Reject", "Approve"],
    targetName: "Loan Status",
    splitSeed: 20260404,
  },
  iris_template: {
    label: "Iris Flowers",
    taskType: TASK_TYPE_MULTICLASS,
    dataFiles: {
      csv: "data/iris/iris.csv",
    },
    inputLabels: ["Sepal Length", "Sepal Width", "Petal Length", "Petal Width"],
    outputSize: 3,
    defaultOutputActivation: "softmax",
    classLabels: ["Setosa", "Versicolor", "Virginica"],
    targetName: "Iris Species",
    splitSeed: 20260414,
  },
  housing_template: {
    label: "Ames Housing Prices",
    taskType: TASK_TYPE_REGRESSION,
    dataFiles: {
      csv: "data/housing/ames_train.csv",
    },
    inputLabels: ["Sq Ft", "Bedrooms", "Bathrooms", "Central Air", "Paved Drive"],
    outputSize: 1,
    defaultOutputActivation: "linear",
    targetName: "Sale Price",
    splitSeed: 20260424,
  },
};
const DEFAULT_LEARNING_RATE = 0.3;
const MIN_EXPERIMENT_ROWS = 1200;
const ACCURACY_HISTORY_LIMIT = 900;
const MAX_SPEED_LEVEL = 6;
const FAST_VISIBLE_SPEED_LEVEL = 5;
const FAST_BATCH_STATUS_STRIDE = 10;
const FAST_BATCH_UI_STRIDE = 8;
const FAST_BATCH_EDGE_REFRESH_STRIDE = 20;
const FAST_BATCH_INFERENCE_REFRESH_STRIDE = 20;
const FAST_BATCH_YIELD_STRIDE = 24;
const HOVER_REFRESH_MS = 500;

let activeDatasetId = DEFAULT_DATASET_ID;
let selectedDataAmount = DEFAULT_DATA_AMOUNT;
let selectedTestSplitPct = DEFAULT_TEST_SPLIT_PCT;
let trainRows = [];
let trainSamples = [];
let testSamples = [];
let datasetCatalogById = {};
let datasetLoadError = null;
let datasetsReady = false;
let activeDatasetContext = null;
let inputNodeCount = BASE_INPUT_NODE_COUNT;
let outputNodeCount = BASE_OUTPUT_NODE_COUNT;
let inputLabels = DEFAULT_LOAN_INPUT_LABELS.slice();

let runCount = 0;
let isBusy = false;
let stopRequested = false;
let trainSingleIndex = 0;
let inferSingleIndex = 0;
let trainLayerState = null;
let inferLayerState = null;
let inferenceResultsBySampleId = new Map();
let modelRevision = 0;
let inferenceResultsRevision = null;
let activeSample = null;
let trainingEpochHistory = [];
let accuracyDrawRaf = null;
let accuracyChartGeometry = null;
let accuracyLossHoverIndex = null;
let hoveredNodeInfo = null;
let hoverRefreshIntervalId = null;

let hiddenLayerSizes = DEFAULT_HIDDEN_LAYER_SIZES.slice();
let hiddenLayerCount = hiddenLayerSizes.length;
let layers = buildLayers(hiddenLayerSizes);
let hiddenLayerActivations = normalizeHiddenLayerActivations([], hiddenLayerCount);
let outputLayerActivation = DEFAULT_OUTPUT_ACTIVATION;
let areWeightSlidersVisible = false;
let areArchitectureVisible = false;
let areAccuracyLossVisible = false;
let areAdvancedVisible = false;
let areResultsCollapsed = false;

const defaultInitialModel = createSeededModel(layers, 0.62, 0.22, 20260406);
let weights = cloneDeep(defaultInitialModel.weights);
let biases = cloneDeep(defaultInitialModel.biases);

const nodeEls = [];
const nodeValueEls = [];
const edgeEls = [];
const edgeLabelEls = [];
const weightSliderEls = [];
const weightSliderFillEls = [];
const weightSliderLabelEls = [];
const weightSliderValueEls = [];
let activeWeightDrag = null;

initializeArchitectureControls();
initializeDatasetControls();
rebuildVisualization();
initializeGraphProgress();
setRunStatus("Loading datasets...");
window.addEventListener("resize", handleWindowResize);
initializeOverlayLayoutObserver();
stopBtn.disabled = true;
syncWeightSliderToggleUi(false);
syncArchitectureToggleUi(false);
syncAccuracyLossToggleUi(false);
syncAdvancedToggleUi(false);
syncResultsCollapseUi(false);
syncNodeGlowMode();
initializeAccuracyChart();
initializeApp();

if (weightsToggleBtn) {
  weightsToggleBtn.addEventListener("click", () => {
    if (activeWeightDrag) {
      finishWeightDrag();
    }
    areWeightSlidersVisible = !areWeightSlidersVisible;
    syncWeightSliderToggleUi(true);
    refreshEdgeLabels();
  });
}

if (architectureToggleBtn) {
  architectureToggleBtn.addEventListener("click", () => {
    areArchitectureVisible = !areArchitectureVisible;
    syncArchitectureToggleUi(true);
  });
}

if (accuracyLossToggleBtn) {
  accuracyLossToggleBtn.addEventListener("click", () => {
    areAccuracyLossVisible = !areAccuracyLossVisible;
    syncAccuracyLossToggleUi(true);
  });
}

if (advancedToggleBtn) {
  advancedToggleBtn.addEventListener("click", () => {
    areAdvancedVisible = !areAdvancedVisible;
    syncAdvancedToggleUi(true);
  });
}

if (resultsCollapseBtn) {
  resultsCollapseBtn.addEventListener("click", () => {
    areResultsCollapsed = !areResultsCollapsed;
    syncResultsCollapseUi(true);
  });
}

trainBtn.addEventListener("click", async () => {
  if (isBusy || !canRunModel()) {
    return;
  }

  const epochCount = getEpochCount();
  const learningRate = getLearningRate();
  const speedLevel = getSpeedLevel();
  const useFastBatchPath = speedLevel >= FAST_VISIBLE_SPEED_LEVEL;
  const keepNodeValuesLive = speedLevel === FAST_VISIBLE_SPEED_LEVEL;
  const statusStride = keepNodeValuesLive ? 4 : Math.max(1, FAST_BATCH_STATUS_STRIDE);
  const uiStride = keepNodeValuesLive ? 1 : Math.max(1, FAST_BATCH_UI_STRIDE);
  const edgeRefreshStride = Math.max(1, FAST_BATCH_EDGE_REFRESH_STRIDE);
  const yieldStride = keepNodeValuesLive ? 1 : Math.max(1, FAST_BATCH_YIELD_STRIDE);
  const trackEpochAccuracy = getTaskType() !== TASK_TYPE_REGRESSION;
  beginRun();
  setGraphProgressTrainingBatch(1, epochCount, 0, trainSamples.length);
  setRunStatus(
    `Training ${trainSamples.length} samples × ${epochCount} epochs (LR ${learningRate.toFixed(2)})...`,
  );

  for (let epoch = 0; epoch < epochCount; epoch += 1) {
    let epochLossTotal = 0;
    let epochSampleCount = 0;
    let epochCorrectCount = 0;

    for (let i = 0; i < trainSamples.length; i += 1) {
      if (stopRequested) {
        if (useFastBatchPath) {
          refreshEdgeLabels();
          refreshInferenceResults();
        }
        handleStop("Training stopped");
        return;
      }
      const sample = trainSamples[i];
      const pass = forwardPass(sample.input);
      const output = getOutputVectorFromPass(pass);
      const sampleLoss = computeSampleLoss(output, sample.targetVector);
      epochLossTotal += sampleLoss;
      epochSampleCount += 1;
      if (trackEpochAccuracy) {
        const predictedClass = getPredictedClassIndex(output);
        const actualClass = getTargetClassIndex(sample.targetVector);
        if (predictedClass === actualClass) {
          epochCorrectCount += 1;
        }
      }
      const sampleStep = i + 1;
      const isLastSample = sampleStep === trainSamples.length;
      const shouldUpdateUi =
        !useFastBatchPath || isLastSample || sampleStep % uiStride === 0;
      const shouldUpdateStatus =
        !useFastBatchPath || isLastSample || sampleStep % statusStride === 0;

      if (shouldUpdateUi) {
        updateSampleMetrics(sample, output);
      }
      if (shouldUpdateStatus) {
        setRunStatus(`Training epoch ${epoch + 1}/${epochCount} sample ${sampleStep}/${trainSamples.length}`);
        setGraphProgressTrainingBatch(epoch + 1, epochCount, sampleStep, trainSamples.length);
      }

      if (useFastBatchPath) {
        if (keepNodeValuesLive && shouldUpdateUi) {
          renderNodeValuesFromPass(pass.activations);
          highlightActivatedNodes(pass.activations);
        }
        const grads = backprop(pass, sample.targetVector);
        applyGradients(grads, learningRate);

        if (isLastSample || sampleStep % edgeRefreshStride === 0) {
          refreshEdgeLabels();
        }

        if (
          sampleStep % yieldStride === 0 &&
          !(await yieldControlInterruptible({ alignWithPaint: keepNodeValuesLive }))
        ) {
          refreshEdgeLabels();
          refreshInferenceResults();
          handleStop("Training stopped");
          return;
        }
        continue;
      }

      if (!(await animateForward(pass.activations, delayFor(80, "batch")))) {
        handleStop("Training stopped");
        return;
      }
      if (!(await sleepInterruptible(delayFor(50, "batch")))) {
        handleStop("Training stopped");
        return;
      }

      const grads = backprop(pass, sample.targetVector);
      if (!(await animateBackward(grads, delayFor(65, "batch")))) {
        handleStop("Training stopped");
        return;
      }
      applyGradients(grads, learningRate);
      refreshEdgeLabels();

      if (!(await sleepInterruptible(delayFor(25, "batch")))) {
        handleStop("Training stopped");
        return;
      }
    }

    const completedEpoch = runCount + 1;
    const epochLoss = epochSampleCount === 0 ? 0 : epochLossTotal / epochSampleCount;
    const epochAccuracy = trackEpochAccuracy && epochSampleCount > 0 ? epochCorrectCount / epochSampleCount : null;
    recordTrainingEpochMetrics(completedEpoch, epochAccuracy, epochLoss);
    runCount = completedEpoch;
    epochMetric.textContent = String(runCount);
  }

  refreshEdgeLabels();
  refreshInferenceResults();
  updateAccuracyLossMetrics();
  scheduleAccuracyChartRender();

  setRunStatus(`Training complete (${epochCount} epoch${epochCount === 1 ? "" : "s"})`);
  finishRun();
});

inferenceBtn.addEventListener("click", async () => {
  if (isBusy || !canRunModel()) {
    return;
  }

  const speedLevel = getSpeedLevel();
  const useFastBatchPath = speedLevel >= FAST_VISIBLE_SPEED_LEVEL;
  const keepNodeValuesLive = speedLevel === FAST_VISIBLE_SPEED_LEVEL;
  const statusStride = keepNodeValuesLive ? 4 : Math.max(1, FAST_BATCH_STATUS_STRIDE);
  const uiStride = keepNodeValuesLive ? 1 : Math.max(1, FAST_BATCH_UI_STRIDE);
  const refreshStride = Math.max(1, FAST_BATCH_INFERENCE_REFRESH_STRIDE);
  const yieldStride = keepNodeValuesLive ? 1 : Math.max(1, FAST_BATCH_YIELD_STRIDE);
  clearInferenceResults();
  beginRun();
  setGraphProgressInferenceBatch(0, testSamples.length);
  setRunStatus(`Running inference on ${testSamples.length} samples...`);

  for (let i = 0; i < testSamples.length; i += 1) {
    if (stopRequested) {
      if (useFastBatchPath) {
        refreshInferenceResults();
      }
      handleStop("Inference stopped");
      return;
    }
    const sample = testSamples[i];
    const pass = forwardPass(sample.input);
    const output = getOutputVectorFromPass(pass);
    const sampleStep = i + 1;
    const isLastSample = sampleStep === testSamples.length;
    const shouldUpdateUi =
      !useFastBatchPath || isLastSample || sampleStep % uiStride === 0;
    const shouldUpdateStatus =
      !useFastBatchPath || isLastSample || sampleStep % statusStride === 0;

    if (shouldUpdateUi) {
      updateSampleMetrics(sample, output);
    }
    recordInferenceResult(sample, output, !useFastBatchPath);
    if (shouldUpdateStatus) {
      setRunStatus(`Running inference sample ${sampleStep}/${testSamples.length}`);
      setGraphProgressInferenceBatch(sampleStep, testSamples.length);
    }

    if (useFastBatchPath) {
      if (keepNodeValuesLive && shouldUpdateUi) {
        renderNodeValuesFromPass(pass.activations);
        highlightActivatedNodes(pass.activations);
      }
      if (isLastSample || sampleStep % refreshStride === 0) {
        refreshInferenceResults();
      }
      if (
        sampleStep % yieldStride === 0 &&
        !(await yieldControlInterruptible({ alignWithPaint: keepNodeValuesLive }))
      ) {
        refreshInferenceResults();
        handleStop("Inference stopped");
        return;
      }
      continue;
    }

    if (!(await animateForward(pass.activations, delayFor(95, "batch")))) {
      handleStop("Inference stopped");
      return;
    }

    if (!(await sleepInterruptible(delayFor(35, "batch")))) {
      handleStop("Inference stopped");
      return;
    }
  }

  refreshInferenceResults();
  setRunStatus("Inference complete");
  finishRun();
});

trainOneBtn.addEventListener("click", async () => {
  if (isBusy || !canRunModel()) {
    return;
  }

  const sample = trainSamples[trainSingleIndex];
  const learningRate = getLearningRate();
  beginRun();
  setGraphProgressSingleSample(trainSingleIndex + 1, trainSamples.length);
  setRunStatus(
    `Training sample ${trainSingleIndex + 1}/${trainSamples.length} (${sample.id}) LR ${learningRate.toFixed(2)}`,
  );

  const pass = forwardPass(sample.input);
  const output = getOutputVectorFromPass(pass);
  updateSampleMetrics(sample, output);

  if (!(await animateForward(pass.activations, delayFor(220, "single")))) {
    handleStop("Training sample stopped");
    return;
  }
  if (!(await sleepInterruptible(delayFor(140, "single")))) {
    handleStop("Training sample stopped");
    return;
  }
  const grads = backprop(pass, sample.targetVector);
  if (!(await animateBackward(grads, delayFor(180, "single")))) {
    handleStop("Training sample stopped");
    return;
  }
  applyGradients(grads, learningRate);
  refreshEdgeLabels();
  refreshInferenceResults();

  trainSingleIndex = (trainSingleIndex + 1) % trainSamples.length;
  setRunStatus(`Training sample complete. Next ${trainSingleIndex + 1}/${trainSamples.length}`);
  finishRun();
});

inferOneBtn.addEventListener("click", async () => {
  if (isBusy || !canRunModel()) {
    return;
  }

  const sample = testSamples[inferSingleIndex];
  beginRun();
  setGraphProgressSingleSample(inferSingleIndex + 1, testSamples.length);
  setRunStatus(`Running one inference sample ${inferSingleIndex + 1}/${testSamples.length} (${sample.id})`);

  const pass = forwardPass(sample.input);
  const output = getOutputVectorFromPass(pass);
  updateSampleMetrics(sample, output);
  recordInferenceResult(sample, output);

  if (!(await animateForward(pass.activations, delayFor(300, "single")))) {
    handleStop("Single-sample inference stopped");
    return;
  }
  if (!(await sleepInterruptible(delayFor(180, "single")))) {
    handleStop("Single-sample inference stopped");
    return;
  }

  inferSingleIndex = (inferSingleIndex + 1) % testSamples.length;
  setRunStatus(`Single-sample inference complete. Next ${inferSingleIndex + 1}/${testSamples.length}`);
  finishRun();
});

trainLayerBtn.addEventListener("click", () => {
  if (isBusy || !canRunModel()) {
    return;
  }

  if (!trainLayerState) {
    const sample = trainSamples[trainSingleIndex];
    const pass = forwardPass(sample.input);
    const output = getOutputVectorFromPass(pass);
    const grads = backprop(pass, sample.targetVector);
    const learningRate = getLearningRate();

    trainLayerState = {
      sample,
      pass,
      grads,
      learningRate,
      output,
      phase: 0,
    };
    inferLayerState = null;

    clearHighlights();
    updateSampleMetrics(sample, output);
    setGraphProgressLayerStep(trainSingleIndex + 1, trainSamples.length, 0, getTrainLayerPhaseTotal());
    setRunStatus(`Train layer step: ${sample.id}`);
    syncNodeGlowMode();
  }

  const done = runTrainLayerPhase(trainLayerState);
  if (done) {
    applyGradients(trainLayerState.grads, trainLayerState.learningRate);
    refreshEdgeLabels();
    refreshInferenceResults();
    clearHighlights();
    trainSingleIndex = (trainSingleIndex + 1) % trainSamples.length;
    setGraphProgressLayerStep(trainSingleIndex + 1, trainSamples.length, null, getTrainLayerPhaseTotal());
    setRunStatus(`Train layer step complete. Next ${trainSingleIndex + 1}/${trainSamples.length}`);
    trainLayerState = null;
    syncNodeGlowMode();
    return;
  }

  setGraphProgressLayerStep(
    trainSingleIndex + 1,
    trainSamples.length,
    trainLayerState.phase + 1,
    getTrainLayerPhaseTotal(),
  );
  setRunStatus(
    `Train layer step ${trainLayerState.phase + 1}/${getTrainLayerPhaseTotal()} on ${trainLayerState.sample.id}`,
  );
  trainLayerState.phase += 1;
  syncNodeGlowMode();
});

inferLayerBtn.addEventListener("click", () => {
  if (isBusy || !canRunModel()) {
    return;
  }

  if (!inferLayerState) {
    const sample = testSamples[inferSingleIndex];
    const pass = forwardPass(sample.input);
    const output = getOutputVectorFromPass(pass);

    inferLayerState = {
      sample,
      pass,
      phase: 0,
    };
    trainLayerState = null;

    clearHighlights();
    updateSampleMetrics(sample, output);
    recordInferenceResult(sample, output);
    setGraphProgressLayerStep(inferSingleIndex + 1, testSamples.length, 0, getInferenceLayerPhaseTotal());
    setRunStatus(`Inference layer step: ${sample.id}`);
    syncNodeGlowMode();
  }

  const done = runInferenceLayerPhase(inferLayerState);
  if (done) {
    inferSingleIndex = (inferSingleIndex + 1) % testSamples.length;
    clearHighlights();
    setGraphProgressLayerStep(inferSingleIndex + 1, testSamples.length, null, getInferenceLayerPhaseTotal());
    setRunStatus(`Inference layer step complete. Next ${inferSingleIndex + 1}/${testSamples.length}`);
    inferLayerState = null;
    syncNodeGlowMode();
    return;
  }

  setGraphProgressLayerStep(
    inferSingleIndex + 1,
    testSamples.length,
    inferLayerState.phase + 1,
    getInferenceLayerPhaseTotal(),
  );
  setRunStatus(
    `Inference layer step ${inferLayerState.phase + 1}/${getInferenceLayerPhaseTotal()} on ${inferLayerState.sample.id}`,
  );
  inferLayerState.phase += 1;
  syncNodeGlowMode();
});

stopBtn.addEventListener("click", () => {
  if (!isBusy) {
    return;
  }
  stopRequested = true;
  setRunStatus("Stopping...");
});

resetBtn.addEventListener("click", () => {
  if (isBusy) {
    return;
  }

  const randomized = createRandomModel(layers, 0.62, 0.22);
  weights = randomized.weights;
  biases = randomized.biases;
  modelRevision += 1;
  runCount = 0;
  trainSingleIndex = 0;
  inferSingleIndex = 0;
  resetView();
  setRunStatus("Randomized weights");
});

resetInferenceBtn.addEventListener("click", () => {
  if (isBusy) {
    return;
  }
  clearInferenceResults();
  setRunStatus("Inference metrics reset");
});

function createRng(seed) {
  let state = seed >>> 0;
  return () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function canRunModel() {
  if (!datasetsReady) {
    const message = datasetLoadError
      ? `Dataset load failed: ${datasetLoadError.message}`
      : "Datasets are still loading. Please wait.";
    setRunStatus(message);
    return false;
  }
  if (trainSamples.length === 0 || testSamples.length === 0) {
    setRunStatus("No dataset samples available with the current split settings");
    return false;
  }
  return true;
}

function getTaskType() {
  return activeDatasetContext?.taskType ?? TASK_TYPE_BINARY;
}

function getOutputVectorFromPass(pass) {
  const output = pass?.activations?.at(-1);
  if (!Array.isArray(output)) {
    return [];
  }
  return output.slice();
}

function getDatasetConfig(datasetId) {
  return DATASET_CONFIGS[datasetId] ?? DATASET_CONFIGS[DEFAULT_DATASET_ID];
}

async function initializeApp() {
  try {
    datasetCatalogById = await loadAllDatasetCatalogs();
    datasetsReady = true;
    datasetLoadError = null;
    applyDatasetSettingsChange("Datasets loaded", { datasetChanged: true });
  } catch (error) {
    datasetLoadError = error instanceof Error ? error : new Error(String(error));
    datasetsReady = false;
    setRunStatus(`Dataset load failed: ${datasetLoadError.message}`);
  }
}

async function loadAllDatasetCatalogs() {
  const entries = Object.entries(DATASET_CONFIGS);
  const loaders = entries.map(async ([datasetId, config]) => {
    const catalog = await loadDatasetCatalog(datasetId, config);
    return [datasetId, catalog];
  });
  const resolved = await Promise.all(loaders);
  return Object.fromEntries(resolved);
}

async function loadDatasetCatalog(datasetId, config) {
  if (datasetId === "loan_current") {
    return loadLoanDatasetCatalog(datasetId, config);
  }
  if (datasetId === "iris_template") {
    return loadIrisDatasetCatalog(datasetId, config);
  }
  if (datasetId === "housing_template") {
    return loadHousingDatasetCatalog(datasetId, config);
  }
  throw new Error(`Unsupported dataset id: ${datasetId}`);
}

async function loadLoanDatasetCatalog(datasetId, config) {
  const trainRows = await fetchCsvRows(config.dataFiles.train);
  const testRows = await fetchCsvRows(config.dataFiles.test);

  const creditValues = trainRows
    .map((row) => toNumber(row.Credit_History))
    .filter((value) => Number.isFinite(value));
  const loanAmountValues = trainRows
    .map((row) => toNumber(row.LoanAmount))
    .filter((value) => Number.isFinite(value));
  const incomeValues = trainRows
    .map((row) => toNumber(row.ApplicantIncome))
    .filter((value) => Number.isFinite(value));

  const creditFallback = creditValues.length === 0 ? 1 : median(creditValues);
  const loanAmountFallback = loanAmountValues.length === 0 ? 120 : median(loanAmountValues);
  const incomeFallback = incomeValues.length === 0 ? 5000 : median(incomeValues);

  const incomeScale = computeMinMax(incomeValues, 0, Math.max(incomeFallback, 1));
  const loanAmountScale = computeMinMax(loanAmountValues, 1, Math.max(loanAmountFallback, 1));

  const labeledSamples = trainRows
    .filter((row) => String(row.Loan_Status ?? "").trim() !== "")
    .map((row) => {
      const creditHistory = clamp01(toNumber(row.Credit_History, creditFallback));
      const married = normalizeLoanYesNo(row.Married);
      const education = String(row.Education ?? "").trim() === "Graduate" ? "Graduate" : "Not Graduate";
      const applicantIncome = Math.max(0, toNumber(row.ApplicantIncome, incomeFallback));
      const loanAmount = Math.max(0, toNumber(row.LoanAmount, loanAmountFallback));
      const status = String(row.Loan_Status ?? "").trim().toUpperCase() === "Y" ? 1 : 0;
      return {
        row: {
          creditHistory,
          married: married ? "Y" : "N",
          education,
          applicantIncome,
          loanAmount,
        },
        input: [
          creditHistory,
          married ? 1 : 0,
          education === "Graduate" ? 1 : 0,
          scaleValue(applicantIncome, incomeScale),
          scaleValue(loanAmount, loanAmountScale),
        ],
        targetVector: [status],
        targetClass: status,
        targetRawValue: status,
      };
    });

  const expanded = expandLoanSamples(labeledSamples, MIN_EXPERIMENT_ROWS, (config.splitSeed ?? 1) + 17);

  return {
    id: datasetId,
    taskType: config.taskType,
    inputLabels: config.inputLabels.slice(),
    inputSize: config.inputLabels.length,
    outputSize: config.outputSize,
    classLabels: config.classLabels?.slice() ?? [],
    targetName: config.targetName ?? "Target",
    defaultOutputActivation: config.defaultOutputActivation ?? DEFAULT_OUTPUT_ACTIVATION,
    splitSeed: config.splitSeed ?? 1,
    labeledSamples: expanded.samples,
    realLabeledRowCount: labeledSamples.length,
    syntheticAugmentedCount: expanded.syntheticCount,
    unlabeledRowCount: testRows.length,
    rawTotalRowCount: trainRows.length + testRows.length,
    targetScale: { min: 0, max: 1 },
  };
}

async function loadIrisDatasetCatalog(datasetId, config) {
  const rows = await fetchCsvRows(config.dataFiles.csv);
  const classLabelLookup = new Map([
    ["setosa", 0],
    ["versicolor", 1],
    ["virginica", 2],
  ]);

  const sepalLengthValues = rows.map((row) => toNumber(row.sepal_length)).filter((value) => Number.isFinite(value));
  const sepalWidthValues = rows.map((row) => toNumber(row.sepal_width)).filter((value) => Number.isFinite(value));
  const petalLengthValues = rows.map((row) => toNumber(row.petal_length)).filter((value) => Number.isFinite(value));
  const petalWidthValues = rows.map((row) => toNumber(row.petal_width)).filter((value) => Number.isFinite(value));

  const sepalLengthScale = computeMinMax(sepalLengthValues, 0, 1);
  const sepalWidthScale = computeMinMax(sepalWidthValues, 0, 1);
  const petalLengthScale = computeMinMax(petalLengthValues, 0, 1);
  const petalWidthScale = computeMinMax(petalWidthValues, 0, 1);

  const labeledSamples = rows
    .map((row) => {
      const speciesRaw = String(row.species ?? "").trim().toLowerCase();
      const targetClass = classLabelLookup.get(speciesRaw);
      if (targetClass === undefined) {
        return null;
      }
      const sepalLength = toNumber(row.sepal_length, 0);
      const sepalWidth = toNumber(row.sepal_width, 0);
      const petalLength = toNumber(row.petal_length, 0);
      const petalWidth = toNumber(row.petal_width, 0);
      const targetVector = [0, 0, 0];
      targetVector[targetClass] = 1;

      return {
        row: {
          sepalLength,
          sepalWidth,
          petalLength,
          petalWidth,
          species: config.classLabels[targetClass],
        },
        input: [
          scaleValue(sepalLength, sepalLengthScale),
          scaleValue(sepalWidth, sepalWidthScale),
          scaleValue(petalLength, petalLengthScale),
          scaleValue(petalWidth, petalWidthScale),
        ],
        targetVector,
        targetClass,
        targetRawValue: targetClass,
      };
    })
    .filter((sample) => sample !== null);

  const expanded = expandIrisSamples(
    labeledSamples,
    MIN_EXPERIMENT_ROWS,
    {
      sepalLengthScale,
      sepalWidthScale,
      petalLengthScale,
      petalWidthScale,
    },
    (config.splitSeed ?? 1) + 31,
  );

  return {
    id: datasetId,
    taskType: config.taskType,
    inputLabels: config.inputLabels.slice(),
    inputSize: config.inputLabels.length,
    outputSize: config.outputSize,
    classLabels: config.classLabels?.slice() ?? [],
    targetName: config.targetName ?? "Target",
    defaultOutputActivation: config.defaultOutputActivation ?? DEFAULT_OUTPUT_ACTIVATION,
    splitSeed: config.splitSeed ?? 1,
    labeledSamples: expanded.samples,
    realLabeledRowCount: labeledSamples.length,
    syntheticAugmentedCount: expanded.syntheticCount,
    unlabeledRowCount: 0,
    rawTotalRowCount: rows.length,
    targetScale: { min: 0, max: 1 },
  };
}

async function loadHousingDatasetCatalog(datasetId, config) {
  const rows = await fetchCsvRows(config.dataFiles.csv);

  const sqftValues = rows.map((row) => toNumber(row.GrLivArea)).filter((value) => Number.isFinite(value));
  const bedroomValues = rows.map((row) => toNumber(row.BedroomAbvGr)).filter((value) => Number.isFinite(value));
  const bathroomValues = rows.map((row) => toNumber(row.FullBath)).filter((value) => Number.isFinite(value));
  const salePriceValues = rows.map((row) => toNumber(row.SalePrice)).filter((value) => Number.isFinite(value));

  const sqftScale = computeMinMax(sqftValues, 0, 1);
  const bedroomScale = computeMinMax(bedroomValues, 0, 1);
  const bathroomScale = computeMinMax(bathroomValues, 0, 1);
  const salePriceScale = computeMinMax(salePriceValues, 0, 1);

  const sqftFallback = median(sqftValues);
  const bedroomFallback = median(bedroomValues);
  const bathroomFallback = median(bathroomValues);
  const salePriceFallback = median(salePriceValues);

  const labeledSamples = rows
    .map((row) => {
      const salePrice = toNumber(row.SalePrice);
      if (!Number.isFinite(salePrice)) {
        return null;
      }
      const grLivArea = Math.max(0, toNumber(row.GrLivArea, sqftFallback));
      const bedroomAbvGr = Math.max(0, toNumber(row.BedroomAbvGr, bedroomFallback));
      const fullBath = Math.max(0, toNumber(row.FullBath, bathroomFallback));
      const centralAir = String(row.CentralAir ?? "").trim().toUpperCase() === "Y";
      const pavedDrive = String(row.PavedDrive ?? "").trim().toUpperCase() === "Y";
      const normalizedTarget = scaleValue(salePrice, salePriceScale);

      return {
        row: {
          grLivArea,
          bedroomAbvGr,
          fullBath,
          centralAir: centralAir ? "Y" : "N",
          pavedDrive: pavedDrive ? "Y" : "N",
          salePrice,
        },
        input: [
          scaleValue(grLivArea, sqftScale),
          scaleValue(bedroomAbvGr, bedroomScale),
          scaleValue(fullBath, bathroomScale),
          centralAir ? 1 : 0,
          pavedDrive ? 1 : 0,
        ],
        targetVector: [normalizedTarget],
        targetClass: null,
        targetRawValue: salePrice,
      };
    })
    .filter((sample) => sample !== null);

  return {
    id: datasetId,
    taskType: config.taskType,
    inputLabels: config.inputLabels.slice(),
    inputSize: config.inputLabels.length,
    outputSize: config.outputSize,
    classLabels: [],
    targetName: config.targetName ?? "Target",
    defaultOutputActivation: config.defaultOutputActivation ?? DEFAULT_OUTPUT_ACTIVATION,
    splitSeed: config.splitSeed ?? 1,
    labeledSamples,
    unlabeledRowCount: 0,
    rawTotalRowCount: rows.length,
    targetScale: {
      min: salePriceScale.min,
      max: salePriceScale.max,
      fallback: salePriceFallback,
    },
  };
}

async function fetchCsvRows(path) {
  const response = await fetch(path, { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`Failed to load ${path} (${response.status})`);
  }
  const csvText = await response.text();
  return parseCsv(csvText);
}

function parseCsv(text) {
  const rows = [];
  let row = [];
  let current = "";
  let inQuotes = false;

  for (let i = 0; i < text.length; i += 1) {
    const char = text[i];
    const next = text[i + 1];

    if (char === "\"") {
      if (inQuotes && next === "\"") {
        current += "\"";
        i += 1;
      } else {
        inQuotes = !inQuotes;
      }
      continue;
    }

    if (char === "," && !inQuotes) {
      row.push(current);
      current = "";
      continue;
    }

    if ((char === "\n" || char === "\r") && !inQuotes) {
      if (char === "\r" && next === "\n") {
        i += 1;
      }
      row.push(current);
      current = "";
      if (row.length > 1 || row[0] !== "") {
        rows.push(row);
      }
      row = [];
      continue;
    }

    current += char;
  }

  if (current !== "" || row.length > 0) {
    row.push(current);
    rows.push(row);
  }

  if (rows.length === 0) {
    return [];
  }

  const headers = rows[0].map((header, index) => {
    const normalized = String(header).trim();
    return index === 0 ? normalized.replace(/^\uFEFF/, "") : normalized;
  });
  return rows.slice(1).map((values) => {
    const record = {};
    for (let i = 0; i < headers.length; i += 1) {
      record[headers[i]] = values[i] ?? "";
    }
    return record;
  });
}

function toNumber(value, fallback = Number.NaN) {
  const normalized = String(value ?? "").trim();
  if (normalized === "" || normalized.toUpperCase() === "NA") {
    return fallback;
  }
  const numeric = Number(normalized);
  return Number.isFinite(numeric) ? numeric : fallback;
}

function computeMinMax(values, fallbackMin = 0, fallbackMax = 1) {
  if (!values.length) {
    return { min: fallbackMin, max: fallbackMax };
  }
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (const value of values) {
    if (!Number.isFinite(value)) {
      continue;
    }
    if (value < min) {
      min = value;
    }
    if (value > max) {
      max = value;
    }
  }
  if (!Number.isFinite(min) || !Number.isFinite(max) || max <= min) {
    return { min: fallbackMin, max: Math.max(fallbackMax, fallbackMin + 1) };
  }
  return { min, max };
}

function scaleValue(value, scale) {
  if (!scale || !Number.isFinite(scale.min) || !Number.isFinite(scale.max) || scale.max <= scale.min) {
    return 0;
  }
  const normalized = (value - scale.min) / (scale.max - scale.min);
  return clamp01(normalized);
}

function unscaleValue(value, scale) {
  if (!scale || !Number.isFinite(scale.min) || !Number.isFinite(scale.max) || scale.max <= scale.min) {
    return value;
  }
  return scale.min + clamp01(value) * (scale.max - scale.min);
}

function clamp01(value) {
  if (!Number.isFinite(value)) {
    return 0;
  }
  return Math.max(0, Math.min(1, value));
}

function median(values) {
  if (!values.length) {
    return 0;
  }
  const sorted = values.slice().sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 0) {
    return (sorted[mid - 1] + sorted[mid]) / 2;
  }
  return sorted[mid];
}

function normalizeLoanYesNo(value) {
  const normalized = String(value ?? "").trim().toUpperCase();
  return normalized === "Y" || normalized === "YES";
}

function expandLoanSamples(baseSamples, minRows, seed) {
  if (baseSamples.length >= minRows || baseSamples.length === 0) {
    return { samples: baseSamples.slice(), syntheticCount: 0 };
  }

  const rng = createRng(seed);
  const expanded = baseSamples.map((sample) => cloneDeep(sample));
  while (expanded.length < minRows) {
    const source = baseSamples[Math.floor(rng() * baseSamples.length)];
    const synthetic = cloneDeep(source);
    const incomeJitter = 1 + (rng() - 0.5) * 0.2;
    const loanJitter = 1 + (rng() - 0.5) * 0.2;
    synthetic.row.applicantIncome = Math.max(0, Math.round(synthetic.row.applicantIncome * incomeJitter));
    synthetic.row.loanAmount = Math.max(1, Math.round(synthetic.row.loanAmount * loanJitter));
    synthetic.input[3] = clamp01(synthetic.input[3] * incomeJitter);
    synthetic.input[4] = clamp01(synthetic.input[4] * loanJitter);
    expanded.push(synthetic);
  }
  return { samples: expanded, syntheticCount: expanded.length - baseSamples.length };
}

function expandIrisSamples(baseSamples, minRows, scales, seed) {
  if (baseSamples.length >= minRows || baseSamples.length === 0) {
    return { samples: baseSamples.slice(), syntheticCount: 0 };
  }

  const rng = createRng(seed);
  const expanded = baseSamples.map((sample) => cloneDeep(sample));
  while (expanded.length < minRows) {
    const source = baseSamples[Math.floor(rng() * baseSamples.length)];
    const synthetic = cloneDeep(source);

    const sepalLength = clampByScale(
      synthetic.row.sepalLength + gaussianNoise(rng) * 0.08,
      scales.sepalLengthScale,
    );
    const sepalWidth = clampByScale(
      synthetic.row.sepalWidth + gaussianNoise(rng) * 0.07,
      scales.sepalWidthScale,
    );
    const petalLength = clampByScale(
      synthetic.row.petalLength + gaussianNoise(rng) * 0.09,
      scales.petalLengthScale,
    );
    const petalWidth = clampByScale(
      synthetic.row.petalWidth + gaussianNoise(rng) * 0.04,
      scales.petalWidthScale,
    );

    synthetic.row.sepalLength = Number(sepalLength.toFixed(2));
    synthetic.row.sepalWidth = Number(sepalWidth.toFixed(2));
    synthetic.row.petalLength = Number(petalLength.toFixed(2));
    synthetic.row.petalWidth = Number(petalWidth.toFixed(2));
    synthetic.input[0] = scaleValue(synthetic.row.sepalLength, scales.sepalLengthScale);
    synthetic.input[1] = scaleValue(synthetic.row.sepalWidth, scales.sepalWidthScale);
    synthetic.input[2] = scaleValue(synthetic.row.petalLength, scales.petalLengthScale);
    synthetic.input[3] = scaleValue(synthetic.row.petalWidth, scales.petalWidthScale);
    expanded.push(synthetic);
  }
  return { samples: expanded, syntheticCount: expanded.length - baseSamples.length };
}

function gaussianNoise(rng) {
  const u1 = Math.max(rng(), Number.EPSILON);
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function clampByScale(value, scale) {
  if (!scale || !Number.isFinite(scale.min) || !Number.isFinite(scale.max)) {
    return value;
  }
  return Math.max(scale.min, Math.min(scale.max, value));
}

function makeSample(baseSample, prefix, index) {
  return {
    id: `${prefix}${String(index + 1).padStart(3, "0")}`,
    row: cloneDeep(baseSample.row),
    input: baseSample.input.slice(),
    targetVector: baseSample.targetVector.slice(),
    targetClass: baseSample.targetClass,
    targetRawValue: baseSample.targetRawValue,
  };
}

function deterministicShuffle(items, seed) {
  const shuffled = items.slice();
  const rng = createRng(seed);
  for (let i = shuffled.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rng() * (i + 1));
    const temp = shuffled[i];
    shuffled[i] = shuffled[j];
    shuffled[j] = temp;
  }
  return shuffled;
}

function rebuildDatasetSamples() {
  const context = datasetCatalogById[activeDatasetId];
  if (!context) {
    trainRows = [];
    trainSamples = [];
    testSamples = [];
    return { selectedAmount: selectedDataAmount, totalRequested: 0, totalUsed: 0, trainCount: 0, testCount: 0 };
  }

  const allLabeled = deterministicShuffle(context.labeledSamples, context.splitSeed);
  const available = allLabeled.length;
  const normalizedAmount = normalizeDataAmount(selectedDataAmount);
  selectedDataAmount = normalizedAmount;
  const totalRequested = normalizedAmount === "max" ? available : normalizedAmount;
  const totalUsed = Math.min(totalRequested, available);
  const testSplitPct = normalizeTestSplitPct(selectedTestSplitPct);
  selectedTestSplitPct = testSplitPct;

  let testCount = Math.floor((totalUsed * testSplitPct) / 100);
  let trainCount = totalUsed - testCount;
  if (totalUsed >= 2) {
    if (trainCount <= 0) {
      trainCount = 1;
      testCount = totalUsed - trainCount;
    } else if (testCount <= 0) {
      testCount = 1;
      trainCount = totalUsed - testCount;
    }
  } else if (totalUsed === 1) {
    trainCount = 1;
    testCount = 0;
  } else {
    trainCount = 0;
    testCount = 0;
  }

  if (dataAmountSelect) {
    dataAmountSelect.value = String(selectedDataAmount);
  }
  if (testSplitSelect) {
    testSplitSelect.value = String(selectedTestSplitPct);
  }

  const trainBase = allLabeled.slice(0, trainCount);
  const testBase = allLabeled.slice(trainCount, trainCount + testCount);

  trainSamples = trainBase.map((sample, index) => makeSample(sample, "TR", index));
  testSamples = testBase.map((sample, index) => makeSample(sample, "TS", index));
  trainRows = trainSamples.map((sample) => sample.row);

  activeDatasetContext = context;
  inputNodeCount = context.inputSize;
  outputNodeCount = context.outputSize;
  inputLabels = context.inputLabels.slice();

  return { selectedAmount: normalizedAmount, totalRequested, totalUsed, trainCount, testCount };
}

function stripTrailingParentheticalLabel(text) {
  return String(text ?? "").replace(/\s*\([^()]*\)\s*$/, "").trim();
}

function initializeDatasetControls() {
  if (!datasetSelect || !dataAmountSelect || !testSplitSelect) {
    return;
  }

  Array.from(datasetSelect.options).forEach((option) => {
    option.textContent = stripTrailingParentheticalLabel(option.textContent);
  });
  datasetSelect.value = activeDatasetId;
  dataAmountSelect.value = String(selectedDataAmount);
  testSplitSelect.value = String(selectedTestSplitPct);

  datasetSelect.addEventListener("change", handleDatasetSelectChange);
  dataAmountSelect.addEventListener("change", handleDataAmountChange);
  testSplitSelect.addEventListener("change", handleTestSplitChange);
  if (epochInput) {
    epochInput.addEventListener("input", handleEpochInputProgressChange);
    epochInput.addEventListener("change", handleEpochInputProgressChange);
  }
}

function handleEpochInputProgressChange() {
  if (isBusy) {
    return;
  }
  clearGraphProgress();
}

function handleDatasetSelectChange() {
  if (!datasetSelect || isBusy || !datasetsReady) {
    return;
  }

  const nextDatasetId = DATASET_CONFIGS[datasetSelect.value] ? datasetSelect.value : DEFAULT_DATASET_ID;
  datasetSelect.value = nextDatasetId;
  if (nextDatasetId === activeDatasetId) {
    return;
  }

  activeDatasetId = nextDatasetId;
  applyDatasetSettingsChange("Dataset updated", { datasetChanged: true });
}

function handleDataAmountChange() {
  if (!dataAmountSelect || isBusy || !datasetsReady) {
    return;
  }

  const nextAmount = normalizeDataAmount(dataAmountSelect.value);
  dataAmountSelect.value = String(nextAmount);
  if (nextAmount === selectedDataAmount) {
    return;
  }

  selectedDataAmount = nextAmount;
  applyDatasetSettingsChange("Data amount changed");
}

function handleTestSplitChange() {
  if (!testSplitSelect || isBusy || !datasetsReady) {
    return;
  }

  const nextPct = normalizeTestSplitPct(testSplitSelect.value);
  testSplitSelect.value = String(nextPct);
  if (nextPct === selectedTestSplitPct) {
    return;
  }

  selectedTestSplitPct = nextPct;
  applyDatasetSettingsChange("Test split changed");
}

function applyDatasetSettingsChange(prefixMessage, options = {}) {
  const { datasetChanged = false } = options;
  const splitInfo = rebuildDatasetSamples();

  if (datasetChanged) {
    outputLayerActivation = activeDatasetContext?.defaultOutputActivation ?? DEFAULT_OUTPUT_ACTIVATION;
    hiddenLayerSizes = normalizeHiddenLayerSizes(hiddenLayerSizes, hiddenLayerCount);
    hiddenLayerCount = hiddenLayerSizes.length;
    layers = buildLayers(hiddenLayerSizes);
    const randomized = createRandomModel(layers, 0.62, 0.22);
    weights = randomized.weights;
    biases = randomized.biases;
    modelRevision += 1;
    rebuildVisualization();
    syncInferenceMetricLabels();
  }

  runCount = 0;
  trainSingleIndex = 0;
  inferSingleIndex = 0;
  trainLayerState = null;
  inferLayerState = null;
  syncOutputActivationControlState();
  resetView();
  const datasetLabel = getDatasetConfig(activeDatasetId).label;
  const unlabeledInfo =
    activeDatasetContext?.unlabeledRowCount > 0
      ? `, ${activeDatasetContext.unlabeledRowCount} unlabeled`
      : "";
  const capInfo = splitInfo.totalUsed < splitInfo.totalRequested ? " (limited by labeled data)" : "";
  const augmentationInfo =
    Number.isFinite(activeDatasetContext?.syntheticAugmentedCount) && activeDatasetContext.syntheticAugmentedCount > 0
      ? `, +${activeDatasetContext.syntheticAugmentedCount} augmented`
      : "";
  const selectedAmountLabel = splitInfo.selectedAmount === "max" ? "Max" : String(splitInfo.selectedAmount);
  updateDataSplitMetric(splitInfo);
  setRunStatus(
    `${prefixMessage}: ${datasetLabel} (${selectedAmountLabel} total @ ${selectedTestSplitPct}% test -> ${splitInfo.trainCount} train, ${splitInfo.testCount} test${unlabeledInfo}${augmentationInfo})${capInfo}`,
  );
}

function updateDataSplitMetric(splitInfo) {
  if (!dataSplitMetric) {
    return;
  }
  const totalLabel = String(splitInfo.totalUsed);
  dataSplitMetric.textContent = `${totalLabel} total | ${splitInfo.trainCount} train | ${splitInfo.testCount} test`;
}

function initializeArchitectureControls() {
  if (!hiddenLayerCountInput || !hiddenLayerSizesEl || !hiddenLayerActivationsEl || !outputActivationChips) {
    return;
  }

  hiddenLayerCountInput.value = String(hiddenLayerCount);
  outputActivationChips.innerHTML = buildOutputActivationChipsMarkup();
  hiddenLayerCountInput.addEventListener("input", handleHiddenLayerCountChange);
  hiddenLayerCountInput.addEventListener("change", handleHiddenLayerCountChange);
  outputActivationChips.addEventListener("click", (event) => {
    const button = event.target instanceof Element ? event.target.closest("button[data-activation]") : null;
    if (!(button instanceof HTMLButtonElement)) {
      return;
    }
    const value = button.dataset.activation ?? "";
    handleOutputActivationChange(value);
  });
  renderHiddenLayerSizeInputs();
  renderHiddenLayerActivationInputs();
  updateArchitectureInputsDisabled(false);
  syncOutputActivationControlState();
}

function handleHiddenLayerCountChange() {
  if (!hiddenLayerCountInput || isBusy) {
    return;
  }

  const nextCount = clampInt(hiddenLayerCountInput.value, 0, MAX_HIDDEN_LAYERS, hiddenLayerCount);
  hiddenLayerCountInput.value = String(nextCount);
  const normalizedSizes = normalizeHiddenLayerSizes(hiddenLayerSizes, nextCount);
  const normalizedActivations = normalizeHiddenLayerActivations(hiddenLayerActivations, nextCount);
  if (
    nextCount === hiddenLayerCount &&
    arrayShallowEqual(normalizedSizes, hiddenLayerSizes) &&
    arrayShallowEqual(normalizedActivations, hiddenLayerActivations)
  ) {
    return;
  }

  hiddenLayerCount = nextCount;
  hiddenLayerSizes = normalizedSizes;
  hiddenLayerActivations = normalizedActivations;
  renderHiddenLayerSizeInputs();
  renderHiddenLayerActivationInputs();
  applyArchitectureChange(`Architecture updated: ${formatArchitectureSummary()}`);
}

function handleHiddenLayerSizeChange(index, inputEl) {
  if (!inputEl || isBusy || index >= hiddenLayerSizes.length) {
    return;
  }

  const nextSize = clampInt(inputEl.value, MIN_HIDDEN_NODES, MAX_HIDDEN_NODES, hiddenLayerSizes[index]);
  inputEl.value = String(nextSize);
  if (hiddenLayerSizes[index] === nextSize) {
    return;
  }

  hiddenLayerSizes[index] = nextSize;
  applyArchitectureChange(`Architecture updated: ${formatArchitectureSummary()}`);
}

function handleHiddenLayerActivationChange(index, rawActivation) {
  if (isBusy || index >= hiddenLayerActivations.length) {
    return;
  }

  const nextActivation = normalizeHiddenActivationName(rawActivation, DEFAULT_HIDDEN_ACTIVATION);
  if (hiddenLayerActivations[index] === nextActivation) {
    renderHiddenLayerActivationInputs();
    return;
  }

  hiddenLayerActivations[index] = nextActivation;
  renderHiddenLayerActivationInputs();
  applyArchitectureChange(`Architecture updated: ${formatArchitectureSummary()}`);
}

function handleOutputActivationChange(rawActivation) {
  if (!outputActivationChips || isBusy) {
    return;
  }

  const lockOutputActivation = Boolean(getLockedOutputActivation(activeDatasetContext?.taskType ?? TASK_TYPE_BINARY));

  if (lockOutputActivation) {
    syncOutputActivationControlState();
    return;
  }

  const nextActivation = normalizeActivationName(rawActivation, DEFAULT_OUTPUT_ACTIVATION);
  if (outputLayerActivation === nextActivation) {
    syncOutputActivationControlState();
    return;
  }

  outputLayerActivation = nextActivation;
  applyArchitectureChange(`Architecture updated: ${formatArchitectureSummary()}`);
}

function buildOutputActivationChipsMarkup() {
  return OUTPUT_ACTIVATION_OPTIONS.map(
    (option) =>
      `<button class="output-activation-chip" type="button" data-activation="${option.value}" aria-pressed="false">${option.label}</button>`,
  ).join("");
}

function getLockedOutputActivation(taskType) {
  if (taskType === TASK_TYPE_MULTICLASS) {
    return "softmax";
  }
  if (taskType === TASK_TYPE_REGRESSION) {
    return "linear";
  }
  return "sigmoid";
}

function getOutputActivationLockMessage(taskType) {
  if (taskType === TASK_TYPE_MULTICLASS) {
    return "Locked to Softmax for multiclass datasets.";
  }
  if (taskType === TASK_TYPE_REGRESSION) {
    return "Locked to Linear for regression datasets.";
  }
  return "Locked to Sigmoid for binary datasets.";
}

function syncOutputActivationControlState() {
  if (!outputActivationChips || !activeDatasetContext) {
    return;
  }

  const lockedActivation = getLockedOutputActivation(activeDatasetContext.taskType);
  outputLayerActivation = lockedActivation ?? normalizeActivationName(outputLayerActivation, DEFAULT_OUTPUT_ACTIVATION);

  const chipButtons = outputActivationChips.querySelectorAll("button[data-activation]");
  for (const chipButton of chipButtons) {
    const value = chipButton.dataset.activation ?? "";
    const isSelected = value === outputLayerActivation;
    chipButton.classList.toggle("is-selected", isSelected);
    chipButton.setAttribute("aria-pressed", String(isSelected));
    chipButton.disabled = true;
  }

  outputActivationChips.classList.add("is-locked");
  outputActivationChips.classList.toggle("is-disabled", Boolean(isBusy));

  if (outputActivationNote) {
    outputActivationNote.textContent = getOutputActivationLockMessage(activeDatasetContext.taskType);
  }
}

function buildActivationOptionsMarkup() {
  return ACTIVATION_OPTIONS.map((option) => `<option value="${option.value}">${option.label}</option>`).join("");
}

function renderHiddenLayerSizeInputs() {
  if (!hiddenLayerSizesEl) {
    return;
  }

  hiddenLayerSizesEl.innerHTML = "";
  if (hiddenLayerSizes.length === 0) {
    const note = document.createElement("p");
    note.className = "architecture-note";
    note.textContent = "No hidden layers. Network is Input to Output.";
    hiddenLayerSizesEl.appendChild(note);
    return;
  }

  for (let i = 0; i < hiddenLayerSizes.length; i += 1) {
    const row = document.createElement("div");
    row.className = "hidden-layer-row";

    const label = document.createElement("label");
    label.setAttribute("for", `hiddenLayerSize${i}`);
    label.textContent = `Hidden ${i + 1} Nodes`;

    const input = document.createElement("input");
    input.id = `hiddenLayerSize${i}`;
    input.type = "number";
    input.min = String(MIN_HIDDEN_NODES);
    input.max = String(MAX_HIDDEN_NODES);
    input.step = "1";
    input.value = String(hiddenLayerSizes[i]);
    input.addEventListener("input", () => handleHiddenLayerSizeChange(i, input));
    input.addEventListener("change", () => handleHiddenLayerSizeChange(i, input));

    row.append(label, input);
    hiddenLayerSizesEl.appendChild(row);
  }
}

function renderHiddenLayerActivationInputs() {
  if (!hiddenLayerActivationsEl) {
    return;
  }

  hiddenLayerActivationsEl.innerHTML = "";
  if (hiddenLayerActivations.length === 0) {
    return;
  }

  for (let i = 0; i < hiddenLayerActivations.length; i += 1) {
    const row = document.createElement("div");
    row.className = "hidden-layer-row hidden-activation-row";

    const label = document.createElement("label");
    label.setAttribute("for", `hiddenLayerActivationChips${i}`);
    label.textContent = `Hidden ${i + 1} Activation`;

    const chips = document.createElement("div");
    chips.className = "hidden-activation-chips";
    chips.id = `hiddenLayerActivationChips${i}`;
    chips.setAttribute("role", "group");
    chips.setAttribute("aria-label", `Hidden layer ${i + 1} activation options`);

    const selectedActivation = normalizeHiddenActivationName(hiddenLayerActivations[i], DEFAULT_HIDDEN_ACTIVATION);
    for (const option of OUTPUT_ACTIVATION_OPTIONS) {
      const chip = document.createElement("button");
      chip.className = "output-activation-chip hidden-activation-chip";
      chip.type = "button";
      chip.textContent = option.label;
      chip.dataset.activation = option.value;
      const isSelected = option.value === selectedActivation;
      chip.classList.toggle("is-selected", isSelected);
      chip.setAttribute("aria-pressed", String(isSelected));
      chip.disabled = isBusy;
      chip.addEventListener("click", () => handleHiddenLayerActivationChange(i, option.value));
      chips.appendChild(chip);
    }

    row.append(label, chips);
    hiddenLayerActivationsEl.appendChild(row);
  }
}

function normalizeHiddenLayerSizes(rawSizes, targetCount) {
  const normalized = [];
  for (let i = 0; i < targetCount; i += 1) {
    const rawValue = rawSizes[i] ?? DEFAULT_HIDDEN_NODES;
    normalized.push(clampInt(rawValue, MIN_HIDDEN_NODES, MAX_HIDDEN_NODES, DEFAULT_HIDDEN_NODES));
  }
  return normalized;
}

function normalizeHiddenLayerActivations(rawActivations, targetCount) {
  const normalized = [];
  for (let i = 0; i < targetCount; i += 1) {
    normalized.push(normalizeHiddenActivationName(rawActivations[i], DEFAULT_HIDDEN_ACTIVATION));
  }
  return normalized;
}

function applyArchitectureChange(statusMessage) {
  hiddenLayerSizes = normalizeHiddenLayerSizes(hiddenLayerSizes, hiddenLayerCount);
  hiddenLayerActivations = normalizeHiddenLayerActivations(hiddenLayerActivations, hiddenLayerCount);
  if (activeDatasetContext) {
    const lockedActivation = getLockedOutputActivation(activeDatasetContext.taskType);
    if (lockedActivation) {
      outputLayerActivation = lockedActivation;
    } else {
      outputLayerActivation = normalizeActivationName(outputLayerActivation, DEFAULT_OUTPUT_ACTIVATION);
    }
  }
  hiddenLayerCount = hiddenLayerSizes.length;
  layers = buildLayers(hiddenLayerSizes);

  const randomized = createRandomModel(layers, 0.62, 0.22);
  weights = randomized.weights;
  biases = randomized.biases;

  modelRevision += 1;
  runCount = 0;
  trainSingleIndex = 0;
  inferSingleIndex = 0;
  trainLayerState = null;
  inferLayerState = null;

  rebuildVisualization();
  syncOutputActivationControlState();
  resetView();
  setRunStatus(statusMessage);
}

function updateArchitectureInputsDisabled(next) {
  if (hiddenLayerCountInput) {
    hiddenLayerCountInput.disabled = next;
  }
  if (!hiddenLayerSizesEl) {
    return;
  }

  const sizeInputs = hiddenLayerSizesEl.querySelectorAll("input");
  for (const input of sizeInputs) {
    input.disabled = next;
  }

  if (!hiddenLayerActivationsEl) {
    return;
  }

  const activationButtons = hiddenLayerActivationsEl.querySelectorAll("button[data-activation]");
  for (const button of activationButtons) {
    button.disabled = next;
  }
  syncOutputActivationControlState();
}

function buildLayers(hiddenSizes) {
  return [inputNodeCount, ...hiddenSizes, outputNodeCount];
}

function getLayerLabel(index) {
  if (index === 0) {
    return "Input";
  }
  if (index === layers.length - 1) {
    return "Output";
  }
  return `Hidden ${index}`;
}

function formatArchitectureSummary() {
  if (hiddenLayerSizes.length === 0) {
    return "0 hidden layers";
  }
  return `${hiddenLayerSizes.length} hidden layer${hiddenLayerSizes.length === 1 ? "" : "s"} (${hiddenLayerSizes.join(",")})`;
}

function syncInferenceMetricLabels() {
  if (!activeDatasetContext || !inferLabelOne || !inferLabelTwo || !inferLabelThree || !inferLabelFour || !inferLabelFive) {
    return;
  }

  if (activeDatasetContext.taskType === TASK_TYPE_REGRESSION) {
    inferLabelOne.textContent = "Samples Evaluated";
    inferLabelTwo.textContent = "MAE";
    inferLabelThree.textContent = "RMSE";
    inferLabelFour.textContent = "R²";
    inferLabelFive.textContent = "—";
    if (inferRowFive) {
      inferRowFive.style.display = "none";
    }
    return;
  }

  inferLabelOne.textContent = "Correct / Total";
  inferLabelTwo.textContent = "Accuracy";
  inferLabelThree.textContent = "Precision";
  inferLabelFour.textContent = "Recall";
  inferLabelFive.textContent = "F1 Score";
  if (inferRowFive) {
    inferRowFive.style.display = "";
  }
}

function createSeededModel(layersRef, weightScale, biasScale, seed) {
  return createModelWithRng(layersRef, weightScale, biasScale, createRng(seed));
}

function createRandomModel(layersRef, weightScale, biasScale) {
  return createModelWithRng(layersRef, weightScale, biasScale, Math.random);
}

function createModelWithRng(layersRef, weightScale, biasScale, rng) {
  const nextWeights = [];
  const nextBiases = [];

  for (let l = 0; l < layersRef.length - 1; l += 1) {
    nextWeights[l] = [];
    for (let i = 0; i < layersRef[l]; i += 1) {
      nextWeights[l][i] = [];
      for (let j = 0; j < layersRef[l + 1]; j += 1) {
        nextWeights[l][i][j] = (rng() * 2 - 1) * weightScale;
      }
    }
    nextBiases[l] = Array.from({ length: layersRef[l + 1] }, () => (rng() * 2 - 1) * biasScale);
  }

  return { weights: nextWeights, biases: nextBiases };
}

function rebuildVisualization() {
  hideInputHoverCard();
  svg.innerHTML = "";
  nodeEls.length = 0;
  nodeValueEls.length = 0;
  edgeEls.length = 0;
  edgeLabelEls.length = 0;
  weightSliderEls.length = 0;
  weightSliderFillEls.length = 0;
  weightSliderLabelEls.length = 0;
  weightSliderValueEls.length = 0;
  buildDiagram();
  buildWeightSliders();
  wireWeightHoverInteractions();
  wireInputNodeHoverInteractions();
}

function buildLayerXPositions(layerCount) {
  const minX = 150;
  const maxX = 790;
  if (layerCount <= 1) {
    return [(minX + maxX) / 2];
  }
  const span = maxX - minX;
  return Array.from({ length: layerCount }, (_, idx) => minX + (span * idx) / (layerCount - 1));
}

function buildDiagram() {
  const height = 560;
  const layerX = buildLayerXPositions(layers.length);

  for (let l = 0; l < layers.length; l += 1) {
    const count = layers[l];
    const yPositions = spacedY(count, height);
    nodeEls[l] = [];
    nodeValueEls[l] = [];

    const layerLabel = svgText(getLayerLabel(l), layerX[l], 48, "layer-label", "middle");
    svg.appendChild(layerLabel);

    for (let i = 0; i < count; i += 1) {
      const group = document.createElementNS("http://www.w3.org/2000/svg", "g");
      const cx = layerX[l];
      const cy = yPositions[i];

      const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      circle.setAttribute("class", "node");
      circle.setAttribute("cx", String(cx));
      circle.setAttribute("cy", String(cy));
      circle.setAttribute("r", String(nodeRadius));

      const valueLabel = svgText("0.000", cx, cy + 4, "node-label", "middle");

      group.append(circle, valueLabel);
      svg.appendChild(group);
      nodeEls[l][i] = circle;
      nodeValueEls[l][i] = valueLabel;

      if (l === 0) {
        const featureLabel = svgText(inputLabels[i], cx - nodeRadius - 14, cy + 4, "feature-label", "end");
        svg.appendChild(featureLabel);
      }
    }
  }

  for (let l = 0; l < layers.length - 1; l += 1) {
    edgeEls[l] = [];
    edgeLabelEls[l] = [];

    for (let i = 0; i < layers[l]; i += 1) {
      edgeEls[l][i] = [];
      edgeLabelEls[l][i] = [];

      for (let j = 0; j < layers[l + 1]; j += 1) {
        const x1 = Number(nodeEls[l][i].getAttribute("cx")) + nodeRadius;
        const y1 = Number(nodeEls[l][i].getAttribute("cy"));
        const x2 = Number(nodeEls[l + 1][j].getAttribute("cx")) - nodeRadius;
        const y2 = Number(nodeEls[l + 1][j].getAttribute("cy"));

        const edge = document.createElementNS("http://www.w3.org/2000/svg", "line");
        edge.setAttribute("class", "edge");
        edge.setAttribute("x1", String(x1));
        edge.setAttribute("y1", String(y1));
        edge.setAttribute("x2", String(x2));
        edge.setAttribute("y2", String(y2));
        svg.prepend(edge);

        const mx = (x1 + x2) / 2;
        const my = (y1 + y2) / 2 + (j - layers[l + 1] / 2) * 3;
        const label = svgText(wFormat(weights[l][i][j]), mx, my, "edge-label", "middle");
        svg.appendChild(label);

        edgeEls[l][i][j] = edge;
        edgeLabelEls[l][i][j] = label;
      }
    }
  }
}

function buildWeightSliders() {
  weightsScroll.innerHTML = "";
  let weightIndex = 1;

  for (let l = 0; l < weights.length; l += 1) {
    const group = document.createElement("section");
    group.className = "weights-group";

    const groupTitle = document.createElement("h4");
    groupTitle.className = "weights-group-title";
    groupTitle.textContent = `Layer ${l + 1}: ${getLayerLabel(l)} -> ${getLayerLabel(l + 1)}`;

    const groupSliders = document.createElement("div");
    groupSliders.className = "weights-group-sliders";
    const groupSlidersRow = document.createElement("div");
    groupSlidersRow.className = "weights-group-sliders-row";

    weightSliderEls[l] = [];
    weightSliderFillEls[l] = [];
    weightSliderLabelEls[l] = [];
    weightSliderValueEls[l] = [];
    for (let i = 0; i < weights[l].length; i += 1) {
      weightSliderEls[l][i] = [];
      weightSliderFillEls[l][i] = [];
      weightSliderLabelEls[l][i] = [];
      weightSliderValueEls[l][i] = [];
      for (let j = 0; j < weights[l][i].length; j += 1) {
        const slider = document.createElement("div");
        slider.className = "weight-slider";
        const weightTag = `W${String(weightIndex).padStart(2, "0")}`;
        slider.title = `${weightTag} (L${l + 1} ${i + 1}->${j + 1})`;
        slider.dataset.weightTag = weightTag;

        const track = document.createElement("div");
        track.className = "weight-slider-track";

        const zero = document.createElement("div");
        zero.className = "weight-slider-zero";

        const fill = document.createElement("div");
        fill.className = "weight-slider-fill positive";

        const value = document.createElement("div");
        value.className = "weight-slider-value";
        value.textContent = wFormat(weights[l][i][j]);

        const label = document.createElement("div");
        label.className = "weight-slider-label";
        label.textContent = weightTag;

        track.append(zero, fill);
        slider.append(value, track, label);
        groupSlidersRow.appendChild(slider);
        weightSliderEls[l][i][j] = slider;
        weightSliderFillEls[l][i][j] = fill;
        weightSliderLabelEls[l][i][j] = label;
        weightSliderValueEls[l][i][j] = value;
        weightIndex += 1;
      }
    }

    groupSliders.appendChild(groupSlidersRow);
    group.append(groupTitle, groupSliders);
    weightsScroll.appendChild(group);
  }
}

function wireWeightHoverInteractions() {
  for (let l = 0; l < weights.length; l += 1) {
    for (let i = 0; i < weights[l].length; i += 1) {
      for (let j = 0; j < weights[l][i].length; j += 1) {
        const edge = edgeEls[l]?.[i]?.[j];
        const slider = weightSliderEls[l]?.[i]?.[j];
        if (!edge || !slider) {
          continue;
        }

        const enter = () => setWeightHoverState(l, i, j, true);
        const leave = () => {
          if (
            activeWeightDrag &&
            activeWeightDrag.layerIndex === l &&
            activeWeightDrag.inputIndex === i &&
            activeWeightDrag.outputIndex === j
          ) {
            return;
          }
          setWeightHoverState(l, i, j, false);
        };

        edge.addEventListener("mouseenter", enter);
        edge.addEventListener("mouseleave", leave);
        slider.addEventListener("mouseenter", enter);
        slider.addEventListener("mouseleave", leave);
        slider.addEventListener("pointerdown", (event) => handleWeightSliderPointerDown(event, l, i, j));
      }
    }
  }
}

function setWeightHoverState(layerIndex, inputIndex, outputIndex, next) {
  const edge = edgeEls[layerIndex]?.[inputIndex]?.[outputIndex];
  const slider = weightSliderEls[layerIndex]?.[inputIndex]?.[outputIndex];
  const value = weightSliderValueEls[layerIndex]?.[inputIndex]?.[outputIndex];
  if (!edge || !slider) {
    return;
  }

  edge.classList.toggle("linked-hover", next);
  slider.classList.toggle("linked-hover", next);
  if (value && next) {
    value.textContent = wFormat(weights[layerIndex][inputIndex][outputIndex]);
  }
}

function handleWeightSliderPointerDown(event, layerIndex, inputIndex, outputIndex) {
  if (isBusy || event.button !== 0 || activeWeightDrag) {
    return;
  }

  const slider = weightSliderEls[layerIndex]?.[inputIndex]?.[outputIndex];
  if (!slider) {
    return;
  }
  const track = slider.querySelector(".weight-slider-track");
  if (!track) {
    return;
  }

  event.preventDefault();
  trainLayerState = null;
  inferLayerState = null;

  activeWeightDrag = {
    pointerId: event.pointerId,
    layerIndex,
    inputIndex,
    outputIndex,
    slider,
    track,
    rangeAbs: Math.max(getMaxAbsWeight() * 1.35, 0.5),
  };

  slider.classList.add("is-dragging");
  slider.classList.add("linked-hover");
  setWeightHoverState(layerIndex, inputIndex, outputIndex, true);
  slider.setPointerCapture(event.pointerId);
  slider.addEventListener("pointermove", onWeightSliderPointerMove);
  slider.addEventListener("pointerup", onWeightSliderPointerUp);
  slider.addEventListener("pointercancel", onWeightSliderPointerCancel);

  updateDraggedWeightFromPointer(event);
}

function onWeightSliderPointerMove(event) {
  if (!activeWeightDrag || event.pointerId !== activeWeightDrag.pointerId) {
    return;
  }
  updateDraggedWeightFromPointer(event);
}

function onWeightSliderPointerUp(event) {
  if (!activeWeightDrag || event.pointerId !== activeWeightDrag.pointerId) {
    return;
  }
  updateDraggedWeightFromPointer(event);
  finishWeightDrag();
}

function onWeightSliderPointerCancel(event) {
  if (!activeWeightDrag || event.pointerId !== activeWeightDrag.pointerId) {
    return;
  }
  finishWeightDrag();
}

function finishWeightDrag() {
  const state = activeWeightDrag;
  if (!state) {
    return;
  }
  activeWeightDrag = null;

  const { slider, pointerId, layerIndex, inputIndex, outputIndex } = state;
  slider.classList.remove("is-dragging");
  slider.removeEventListener("pointermove", onWeightSliderPointerMove);
  slider.removeEventListener("pointerup", onWeightSliderPointerUp);
  slider.removeEventListener("pointercancel", onWeightSliderPointerCancel);
  if (slider.hasPointerCapture(pointerId)) {
    slider.releasePointerCapture(pointerId);
  }
  if (!slider.matches(":hover")) {
    setWeightHoverState(layerIndex, inputIndex, outputIndex, false);
  }

  const weightTag = slider.dataset.weightTag ?? "weight";
  setRunStatus(`Adjusted ${weightTag} to ${wFormat(weights[layerIndex][inputIndex][outputIndex])}`);
}

function updateDraggedWeightFromPointer(event) {
  const state = activeWeightDrag;
  if (!state) {
    return;
  }

  const rect = state.track.getBoundingClientRect();
  const localY = Math.max(0, Math.min(event.clientY - rect.top, rect.height));
  const normalized = (0.5 - localY / rect.height) * 2;
  const nextWeight = normalized * state.rangeAbs;
  setWeightFromDrag(state.layerIndex, state.inputIndex, state.outputIndex, nextWeight);
}

function setWeightFromDrag(layerIndex, inputIndex, outputIndex, nextWeight) {
  weights[layerIndex][inputIndex][outputIndex] = nextWeight;
  modelRevision += 1;
  refreshEdgeLabels();
  refreshInferenceResults();
  refreshActiveSamplePreview();
}

function refreshActiveSamplePreview() {
  if (!activeSample) {
    return;
  }

  const pass = forwardPass(activeSample.input);
  for (let layerIndex = 0; layerIndex < pass.activations.length; layerIndex += 1) {
    updateNodeLayerValues(pass.activations, layerIndex);
  }

  const output = getOutputVectorFromPass(pass);
  updateSampleMetrics(activeSample, output);
}

async function animateForward(activations, delayMs) {
  if (delayMs <= 0) {
    clearHighlights();
    for (let layer = 0; layer < edgeEls.length; layer += 1) {
      if (stopRequested) {
        return false;
      }
      updateNodeLayerValues(activations, layer);
      updateNodeLayerValues(activations, layer + 1);
    }
    clearHighlights();
    return true;
  }

  clearHighlights();

  setLayerNodeState(0, "active");
  updateNodeLayerValues(activations, 0);
  if (!(await sleepInterruptible(delayMs))) {
    return false;
  }

  for (let layer = 0; layer < edgeEls.length; layer += 1) {
    if (stopRequested) {
      return false;
    }
    setEdgeLayerState(layer, "active");
    if (!(await sleepInterruptible(delayMs))) {
      return false;
    }

    setLayerNodeState(layer, null);
    setEdgeLayerState(layer, null);
    setLayerNodeState(layer + 1, "active");
    updateNodeLayerValues(activations, layer + 1);

    if (!(await sleepInterruptible(delayMs))) {
      return false;
    }
  }
  return true;
}

async function animateBackward(grads, delayMs) {
  if (delayMs <= 0) {
    clearHighlights();
    for (let layer = edgeEls.length - 1; layer >= 0; layer -= 1) {
      if (stopRequested) {
        return false;
      }
      updateGradientLabelsForLayer(grads, layer);
    }
    clearHighlights();
    return true;
  }

  clearHighlights();
  setLayerNodeState(nodeEls.length - 1, "backprop");
  if (!(await sleepInterruptible(delayMs))) {
    return false;
  }

  for (let layer = edgeEls.length - 1; layer >= 0; layer -= 1) {
    if (stopRequested) {
      return false;
    }
    setEdgeLayerState(layer, "backprop");
    for (let i = 0; i < edgeEls[layer].length; i += 1) {
      for (let j = 0; j < edgeEls[layer][i].length; j += 1) {
        const delta = grads.weightGrads[layer][i][j];
        edgeLabelEls[layer][i][j].textContent = `${wFormat(weights[layer][i][j])} (g:${aFormat(delta)})`;
      }
    }
    if (!(await sleepInterruptible(delayMs))) {
      return false;
    }

    setLayerNodeState(layer + 1, null);
    setEdgeLayerState(layer, null);
    setLayerNodeState(layer, "backprop");

    if (!(await sleepInterruptible(delayMs))) {
      return false;
    }
  }
  return true;
}

function clearHighlights() {
  for (const layer of nodeEls) {
    for (const node of layer) {
      node.classList.remove("active", "backprop");
    }
  }

  for (const layer of edgeEls) {
    for (const row of layer) {
      for (const edge of row) {
        edge.classList.remove("active", "backprop");
      }
    }
  }
}

function runTrainLayerPhase(state) {
  const edgeCount = layers.length - 1;
  if (state.phase === 0) {
    clearHighlights();
    setLayerNodeState(0, "active");
    updateNodeLayerValues(state.pass.activations, 0);
    return false;
  }

  let cursor = 1;
  for (let layer = 0; layer < edgeCount; layer += 1) {
    if (state.phase === cursor) {
      setLayerNodeState(layer, null);
      setEdgeLayerState(layer, "active");
      return false;
    }
    cursor += 1;

    if (state.phase === cursor) {
      setEdgeLayerState(layer, null);
      setLayerNodeState(layer + 1, "active");
      updateNodeLayerValues(state.pass.activations, layer + 1);
      return false;
    }
    cursor += 1;
  }

  if (state.phase === cursor) {
    setLayerNodeState(edgeCount, "backprop");
    return false;
  }
  cursor += 1;

  for (let layer = edgeCount - 1; layer >= 0; layer -= 1) {
    if (state.phase === cursor) {
      setLayerNodeState(layer + 1, null);
      setEdgeLayerState(layer, "backprop");
      updateGradientLabelsForLayer(state.grads, layer);
      return false;
    }
    cursor += 1;

    if (state.phase === cursor) {
      setEdgeLayerState(layer, null);
      setLayerNodeState(layer, "backprop");
      return false;
    }
    cursor += 1;
  }

  if (state.phase === cursor) {
    clearHighlights();
    return true;
  }

  return false;
}

function runInferenceLayerPhase(state) {
  const edgeCount = layers.length - 1;
  if (state.phase === 0) {
    clearHighlights();
    setLayerNodeState(0, "active");
    updateNodeLayerValues(state.pass.activations, 0);
    return false;
  }

  let cursor = 1;
  for (let layer = 0; layer < edgeCount; layer += 1) {
    if (state.phase === cursor) {
      setLayerNodeState(layer, null);
      setEdgeLayerState(layer, "active");
      return false;
    }
    cursor += 1;

    if (state.phase === cursor) {
      setEdgeLayerState(layer, null);
      setLayerNodeState(layer + 1, "active");
      updateNodeLayerValues(state.pass.activations, layer + 1);
      return false;
    }
    cursor += 1;
  }

  if (state.phase === cursor) {
    clearHighlights();
    return true;
  }

  return false;
}

function getTrainLayerPhaseTotal() {
  const edgeCount = layers.length - 1;
  return 3 + edgeCount * 4;
}

function getInferenceLayerPhaseTotal() {
  const edgeCount = layers.length - 1;
  return 2 + edgeCount * 2;
}

function updateGradientLabelsForLayer(grads, layerIndex) {
  for (let i = 0; i < edgeEls[layerIndex].length; i += 1) {
    for (let j = 0; j < edgeEls[layerIndex][i].length; j += 1) {
      const delta = grads.weightGrads[layerIndex][i][j];
      edgeLabelEls[layerIndex][i][j].textContent = `${wFormat(weights[layerIndex][i][j])} (g:${aFormat(delta)})`;
    }
  }
}

function setLayerNodeState(layerIndex, state) {
  const layer = nodeEls[layerIndex];
  if (!layer) {
    return;
  }
  for (const node of layer) {
    node.classList.remove("active", "backprop");
    if (state) {
      node.classList.add(state);
    }
  }
}

function setEdgeLayerState(layerIndex, state) {
  const layer = edgeEls[layerIndex];
  if (!layer) {
    return;
  }
  for (const row of layer) {
    for (const edge of row) {
      edge.classList.remove("active", "backprop");
      if (state) {
        edge.classList.add(state);
      }
    }
  }
}

function updateNodeLayerValues(activations, layerIndex) {
  const values = activations[layerIndex];
  if (!values) {
    return;
  }
  for (let i = 0; i < values.length; i += 1) {
    const value = values[i];
    nodeValueEls[layerIndex][i].textContent = aFormat(value);
    setNodeActivationVisual(layerIndex, i, value);
  }
}

function renderNodeValuesFromPass(activations) {
  clearHighlights();
  for (let layerIndex = 0; layerIndex < activations.length; layerIndex += 1) {
    updateNodeLayerValues(activations, layerIndex);
  }
}

function highlightActivatedNodes(activations) {
  for (let layerIndex = 0; layerIndex < activations.length; layerIndex += 1) {
    setLayerNodeState(layerIndex, "active");
  }
}

function setNodeActivationVisual(layerIndex, nodeIndex, rawValue) {
  const node = nodeEls[layerIndex]?.[nodeIndex];
  if (!node) {
    return;
  }

  const normalized = Math.max(0, Math.min(1, Number(rawValue)));
  const strength = Math.pow(normalized, 0.86);
  const fillAlpha = 0.16 + strength * 0.56;
  const strokeAlpha = 0.34 + strength * 0.56;
  const strokeWidth = 1.35 + strength * 1.9;
  const glowRadius = 3 + strength * 15;
  const glowAlpha = 0.1 + strength * 0.6;
  const activeFillAlpha = 0.14 + strength * 0.54;
  const activeStrokeAlpha = 0.38 + strength * 0.56;
  const activeStrokeWidth = 1.6 + strength * 1.6;
  const activeGlowRadius = 4 + strength * 15;
  const activeGlowAlpha = 0.16 + strength * 0.64;
  const backFillAlpha = 0.12 + strength * 0.5;
  const backStrokeAlpha = 0.4 + strength * 0.54;
  const backStrokeWidth = 1.6 + strength * 1.6;
  const backGlowRadius = 4 + strength * 15;
  const backGlowAlpha = 0.16 + strength * 0.66;

  node.style.setProperty("--node-fill", `rgba(197, 206, 214, ${fillAlpha.toFixed(3)})`);
  node.style.setProperty("--node-stroke", `rgba(233, 242, 248, ${strokeAlpha.toFixed(3)})`);
  node.style.setProperty("--node-width", strokeWidth.toFixed(3));
  node.style.setProperty(
    "--node-glow",
    `drop-shadow(0 0 ${glowRadius.toFixed(2)}px rgba(235, 243, 248, ${glowAlpha.toFixed(3)}))`,
  );
  node.style.setProperty("--node-layer-active-fill", `rgba(102, 184, 255, ${activeFillAlpha.toFixed(3)})`);
  node.style.setProperty("--node-layer-active-stroke", `rgba(132, 217, 255, ${activeStrokeAlpha.toFixed(3)})`);
  node.style.setProperty("--node-layer-active-width", activeStrokeWidth.toFixed(3));
  node.style.setProperty(
    "--node-layer-active-glow",
    `drop-shadow(0 0 ${activeGlowRadius.toFixed(2)}px rgba(104, 206, 255, ${activeGlowAlpha.toFixed(3)}))`,
  );
  node.style.setProperty("--node-layer-back-fill", `rgba(255, 123, 123, ${backFillAlpha.toFixed(3)})`);
  node.style.setProperty("--node-layer-back-stroke", `rgba(255, 143, 143, ${backStrokeAlpha.toFixed(3)})`);
  node.style.setProperty("--node-layer-back-width", backStrokeWidth.toFixed(3));
  node.style.setProperty(
    "--node-layer-back-glow",
    `drop-shadow(0 0 ${backGlowRadius.toFixed(2)}px rgba(255, 123, 123, ${backGlowAlpha.toFixed(3)}))`,
  );
}

function forwardPass(input) {
  const activations = [input.slice()];
  const zValues = [];

  let a = input.slice();
  for (let l = 0; l < weights.length; l += 1) {
    const z = [];
    const activationName = getLayerActivationForConnection(l, weights.length);

    for (let j = 0; j < weights[l][0].length; j += 1) {
      let sum = biases[l][j];
      for (let i = 0; i < a.length; i += 1) {
        sum += a[i] * weights[l][i][j];
      }
      z.push(sum);
    }

    const nextA = activationName === "softmax" ? softmax(z) : z.map((value) => activate(value, activationName));

    zValues.push(z);
    activations.push(nextA);
    a = nextA;
  }

  return { activations, zValues };
}

function forwardPassWith(weightsRef, biasesRef, input) {
  const activations = [input.slice()];
  const zValues = [];

  let a = input.slice();
  for (let l = 0; l < weightsRef.length; l += 1) {
    const z = [];
    const activationName = getLayerActivationForConnection(l, weightsRef.length);

    for (let j = 0; j < weightsRef[l][0].length; j += 1) {
      let sum = biasesRef[l][j];
      for (let i = 0; i < a.length; i += 1) {
        sum += a[i] * weightsRef[l][i][j];
      }
      z.push(sum);
    }

    const nextA = activationName === "softmax" ? softmax(z) : z.map((value) => activate(value, activationName));

    zValues.push(z);
    activations.push(nextA);
    a = nextA;
  }

  return { activations, zValues };
}

function backprop(pass, target) {
  const { activations, zValues } = pass;
  const layerCount = weights.length;
  const deltas = Array(layerCount);
  const weightGrads = Array(layerCount);
  const biasGrads = Array(layerCount);

  const lastLayerIndex = layerCount - 1;
  const outputActivation = getLayerActivationForConnection(lastLayerIndex, layerCount);
  const outputActivations = activations[lastLayerIndex + 1];
  const outputZValues = zValues[lastLayerIndex];
  deltas[lastLayerIndex] = [];
  for (let j = 0; j < outputActivations.length; j += 1) {
    const activation = outputActivations[j];
    const targetValue = target[j] ?? 0;
    const delta = computeOutputDelta(activation, targetValue, outputZValues[j], outputActivation);
    deltas[lastLayerIndex][j] = delta;
  }

  for (let l = layerCount - 2; l >= 0; l -= 1) {
    const layerActivation = getLayerActivationForConnection(l, layerCount);
    deltas[l] = [];
    for (let i = 0; i < activations[l + 1].length; i += 1) {
      let sum = 0;
      for (let j = 0; j < deltas[l + 1].length; j += 1) {
        sum += weights[l + 1][i][j] * deltas[l + 1][j];
      }
      deltas[l][i] = sum * activationPrimeFromZ(zValues[l][i], layerActivation);
    }
  }

  for (let l = 0; l < layerCount; l += 1) {
    weightGrads[l] = [];
    biasGrads[l] = [];
    for (let i = 0; i < weights[l].length; i += 1) {
      weightGrads[l][i] = [];
      for (let j = 0; j < weights[l][i].length; j += 1) {
        weightGrads[l][i][j] = activations[l][i] * deltas[l][j];
      }
    }
    for (let j = 0; j < deltas[l].length; j += 1) {
      biasGrads[l][j] = deltas[l][j];
    }
  }

  return { weightGrads, biasGrads };
}

function backpropWith(weightsRef, pass, target) {
  const { activations, zValues } = pass;
  const layerCount = weightsRef.length;
  const deltas = Array(layerCount);
  const weightGrads = Array(layerCount);
  const biasGrads = Array(layerCount);

  const lastLayerIndex = layerCount - 1;
  const outputActivation = getLayerActivationForConnection(lastLayerIndex, layerCount);
  const outputActivations = activations[lastLayerIndex + 1];
  const outputZValues = zValues[lastLayerIndex];
  deltas[lastLayerIndex] = [];
  for (let j = 0; j < outputActivations.length; j += 1) {
    const activation = outputActivations[j];
    const targetValue = target[j] ?? 0;
    const delta = computeOutputDelta(activation, targetValue, outputZValues[j], outputActivation);
    deltas[lastLayerIndex][j] = delta;
  }

  for (let l = layerCount - 2; l >= 0; l -= 1) {
    const layerActivation = getLayerActivationForConnection(l, layerCount);
    deltas[l] = [];
    for (let i = 0; i < activations[l + 1].length; i += 1) {
      let sum = 0;
      for (let j = 0; j < deltas[l + 1].length; j += 1) {
        sum += weightsRef[l + 1][i][j] * deltas[l + 1][j];
      }
      deltas[l][i] = sum * activationPrimeFromZ(zValues[l][i], layerActivation);
    }
  }

  for (let l = 0; l < layerCount; l += 1) {
    weightGrads[l] = [];
    biasGrads[l] = [];
    for (let i = 0; i < weightsRef[l].length; i += 1) {
      weightGrads[l][i] = [];
      for (let j = 0; j < weightsRef[l][i].length; j += 1) {
        weightGrads[l][i][j] = activations[l][i] * deltas[l][j];
      }
    }
    for (let j = 0; j < deltas[l].length; j += 1) {
      biasGrads[l][j] = deltas[l][j];
    }
  }

  return { weightGrads, biasGrads };
}

function computeOutputDelta(activation, target, zValue, outputActivation) {
  if (outputActivation === "softmax" || outputActivation === "linear") {
    return activation - target;
  }
  return (activation - target) * activationPrimeFromZ(zValue, outputActivation);
}

function applyGradients(grads, learningRate) {
  for (let l = 0; l < weights.length; l += 1) {
    for (let i = 0; i < weights[l].length; i += 1) {
      for (let j = 0; j < weights[l][i].length; j += 1) {
        weights[l][i][j] -= learningRate * grads.weightGrads[l][i][j];
      }
    }
    for (let j = 0; j < biases[l].length; j += 1) {
      biases[l][j] -= learningRate * grads.biasGrads[l][j];
    }
  }
  modelRevision += 1;
}

function applyGradientsWith(weightsRef, biasesRef, grads, learningRate) {
  for (let l = 0; l < weightsRef.length; l += 1) {
    for (let i = 0; i < weightsRef[l].length; i += 1) {
      for (let j = 0; j < weightsRef[l][i].length; j += 1) {
        weightsRef[l][i][j] -= learningRate * grads.weightGrads[l][i][j];
      }
    }
    for (let j = 0; j < biasesRef[l].length; j += 1) {
      biasesRef[l][j] -= learningRate * grads.biasGrads[l][j];
    }
  }
}

function refreshEdgeLabels() {
  const shouldUpdateWeightDock = areWeightSlidersVisible;
  const maxAbsWeight = shouldUpdateWeightDock ? getMaxAbsWeight() : 1;

  for (let l = 0; l < edgeLabelEls.length; l += 1) {
    for (let i = 0; i < edgeLabelEls[l].length; i += 1) {
      for (let j = 0; j < edgeLabelEls[l][i].length; j += 1) {
        const weight = weights[l][i][j];
        edgeLabelEls[l][i][j].textContent = wFormat(weight);
        if (shouldUpdateWeightDock) {
          updateWeightSlider(l, i, j, weight, maxAbsWeight);
          updateEdgeWeightIntensity(l, i, j, weight, maxAbsWeight);
        }
      }
    }
  }
}

function syncWeightSliderToggleUi(announceChange) {
  if (weightsDock) {
    weightsDock.classList.toggle("dock-hidden", !areWeightSlidersVisible);
  }
  if (!areWeightSlidersVisible) {
    clearEdgeWeightIntensityStyles();
  }
  setFeatureToggleButtonState(weightsToggleBtn, areWeightSlidersVisible);
  alignGraphProgressToSimulationArea();

  if (announceChange) {
    setRunStatus(
      areWeightSlidersVisible
        ? "Weight sliders and edge intensity enabled"
        : "Weight sliders and edge intensity disabled",
    );
  }
}

function clearEdgeWeightIntensityStyles() {
  for (let layerIndex = 0; layerIndex < edgeEls.length; layerIndex += 1) {
    const layer = edgeEls[layerIndex];
    for (let inputIndex = 0; inputIndex < layer.length; inputIndex += 1) {
      const row = layer[inputIndex];
      for (let outputIndex = 0; outputIndex < row.length; outputIndex += 1) {
        const edge = row[outputIndex];
        edge.style.removeProperty("--edge-base-stroke");
        edge.style.removeProperty("--edge-base-width");
        edge.style.removeProperty("--edge-base-opacity");
      }
    }
  }
}

function syncArchitectureToggleUi(announceChange) {
  if (architectureDock) {
    architectureDock.classList.toggle("dock-hidden", !areArchitectureVisible);
  }
  setFeatureToggleButtonState(architectureToggleBtn, areArchitectureVisible);
  alignGraphProgressToSimulationArea();

  if (announceChange) {
    setRunStatus(areArchitectureVisible ? "Architecture controls enabled" : "Architecture controls hidden");
  }
}

function syncAccuracyLossToggleUi(announceChange) {
  if (accuracyLossDock) {
    accuracyLossDock.classList.toggle("dock-hidden", !areAccuracyLossVisible);
  }
  setFeatureToggleButtonState(accuracyLossToggleBtn, areAccuracyLossVisible);

  if (areAccuracyLossVisible) {
    resizeAccuracyCanvas();
    scheduleAccuracyChartRender();
  } else {
    hideAccuracyChartTooltip();
    accuracyLossHoverIndex = null;
  }
  alignGraphProgressToSimulationArea();

  if (announceChange) {
    setRunStatus(areAccuracyLossVisible ? "Accuracy and loss chart enabled" : "Accuracy and loss chart hidden");
  }
}

function syncAdvancedToggleUi(announceChange) {
  if (advancedControls) {
    advancedControls.classList.toggle("dock-hidden", !areAdvancedVisible);
  }
  setFeatureToggleButtonState(advancedToggleBtn, areAdvancedVisible);

  if (announceChange) {
    setRunStatus(areAdvancedVisible ? "Advanced controls enabled" : "Advanced controls hidden");
  }
}

function syncResultsCollapseUi(announceChange) {
  if (!resultsCollapseBtn || !resultsSectionBody) {
    return;
  }
  resultsSectionBody.classList.toggle("is-collapsed", areResultsCollapsed);
  resultsSectionBody.setAttribute("aria-hidden", String(areResultsCollapsed));
  resultsCollapseBtn.setAttribute("aria-expanded", String(!areResultsCollapsed));
  resultsCollapseBtn.textContent = areResultsCollapsed ? "Expand" : "Collapse";
  if (announceChange) {
    setRunStatus(areResultsCollapsed ? "Results panel collapsed" : "Results panel expanded");
  }
}

function setFeatureToggleButtonState(buttonEl, isOn) {
  if (!buttonEl) {
    return;
  }
  buttonEl.classList.toggle("is-on", isOn);
  buttonEl.setAttribute("aria-pressed", String(isOn));
  const toggleText = buttonEl.querySelector(".weights-toggle-text");
  if (toggleText) {
    toggleText.textContent = isOn ? "On" : "Off";
  }
}

function updateEdgeWeightIntensity(layerIndex, inputIndex, outputIndex, value, maxAbsWeight) {
  const edge = edgeEls[layerIndex]?.[inputIndex]?.[outputIndex];
  if (!edge) {
    return;
  }

  if (!areWeightSlidersVisible) {
    edge.style.removeProperty("--edge-base-stroke");
    edge.style.removeProperty("--edge-base-width");
    edge.style.removeProperty("--edge-base-opacity");
    return;
  }

  const ratio = Math.min(Math.abs(value) / maxAbsWeight, 1);
  const alpha = 0.24 + ratio * 0.68;
  const strokeColor =
    value >= 0
      ? `rgba(126, 255, 217, ${alpha.toFixed(3)})`
      : `rgba(255, 143, 128, ${alpha.toFixed(3)})`;
  const width = 1 + ratio * 2.2;
  const opacity = 0.56 + ratio * 0.44;

  edge.style.setProperty("--edge-base-stroke", strokeColor);
  edge.style.setProperty("--edge-base-width", width.toFixed(3));
  edge.style.setProperty("--edge-base-opacity", opacity.toFixed(3));
}

function resetView() {
  trainLayerState = null;
  inferLayerState = null;
  clearGraphProgress();
  syncNodeGlowMode();
  clearHighlights();
  refreshEdgeLabels();

  const first = trainSamples[0];
  if (!first) {
    for (let l = 0; l < nodeValueEls.length; l += 1) {
      for (let i = 0; i < nodeValueEls[l].length; i += 1) {
        nodeValueEls[l][i].textContent = "0.000";
        setNodeActivationVisual(l, i, 0);
      }
    }
    activeSample = null;
    targetBadge.textContent = "--";
    decisionBadge.textContent = "--";
    epochMetric.textContent = String(runCount);
    clearInferenceResults();
    clearTrainingEpochHistory();
    alignGraphBadgesToOutputNode();
    return;
  }

  const pass = forwardPass(first.input);
  for (let l = 0; l < pass.activations.length; l += 1) {
    for (let i = 0; i < pass.activations[l].length; i += 1) {
      const nextValue = l === 0 ? pass.activations[l][i] : 0;
      nodeValueEls[l][i].textContent = aFormat(nextValue);
      setNodeActivationVisual(l, i, nextValue);
    }
  }

  updateSampleMetrics(first, null);
  decisionBadge.textContent = "--";
  epochMetric.textContent = String(runCount);

  clearInferenceResults();
  clearTrainingEpochHistory();
  setRunStatus("Idle");
  alignGraphBadgesToOutputNode();
}

function updateSampleMetrics(sample, output) {
  if (!sample) {
    activeSample = null;
    targetBadge.textContent = "--";
    decisionBadge.textContent = "--";
    return;
  }

  activeSample = sample;
  targetBadge.textContent = describeTargetValue(sample);

  if (output !== null) {
    decisionBadge.textContent = describeDecisionValue(output);
  }
}

function refreshInferenceResults() {
  const summary = computeInferenceSummary();
  if (summary.total === 0) {
    inferCorrectMetric.textContent = "--";
    inferAccuracyMetric.textContent = "--";
    inferPrecisionMetric.textContent = "--";
    inferRecallMetric.textContent = "--";
    inferF1Metric.textContent = "--";
    refreshConfusionMatrix(summary);
    return;
  }

  if (summary.mode === TASK_TYPE_REGRESSION) {
    inferCorrectMetric.textContent = String(summary.total);
    inferAccuracyMetric.textContent = formatNumeric(summary.mae);
    inferPrecisionMetric.textContent = formatNumeric(summary.rmse);
    inferRecallMetric.textContent = formatNumeric(summary.r2);
    inferF1Metric.textContent = "--";
    refreshConfusionMatrix(summary);
    return;
  }

  inferCorrectMetric.textContent = `${summary.correct}/${summary.total}`;
  inferAccuracyMetric.textContent = formatPct(summary.accuracy);
  inferPrecisionMetric.textContent = formatPct(summary.precision);
  inferRecallMetric.textContent = formatPct(summary.recall);
  inferF1Metric.textContent = formatPct(summary.f1);
  refreshConfusionMatrix(summary);
}

function computeInferenceSummary() {
  if (inferenceResultsRevision !== modelRevision) {
    return {
      mode: getTaskType(),
      total: 0,
      correct: 0,
      accuracy: 0,
      precision: 0,
      recall: 0,
      f1: 0,
      mae: 0,
      rmse: 0,
      r2: 0,
      classCount: 0,
      classLabels: [],
      confusionMatrix: [],
    };
  }

  const mode = getTaskType();
  const evaluated = [];

  for (const sample of testSamples) {
    if (!inferenceResultsBySampleId.has(sample.id)) {
      continue;
    }
    evaluated.push({ sample, prediction: inferenceResultsBySampleId.get(sample.id) });
  }

  if (mode === TASK_TYPE_REGRESSION) {
    let absoluteErrorSum = 0;
    let squaredErrorSum = 0;
    let targetSum = 0;
    for (const item of evaluated) {
      targetSum += item.sample.targetRawValue;
    }
    const meanTarget = evaluated.length === 0 ? 0 : targetSum / evaluated.length;
    let totalVariance = 0;
    for (const item of evaluated) {
      const actual = item.sample.targetRawValue;
      const predicted = item.prediction.rawValue;
      const diff = predicted - actual;
      absoluteErrorSum += Math.abs(diff);
      squaredErrorSum += diff * diff;
      const centered = actual - meanTarget;
      totalVariance += centered * centered;
    }
    const total = evaluated.length;
    const mae = total === 0 ? 0 : absoluteErrorSum / total;
    const rmse = total === 0 ? 0 : Math.sqrt(squaredErrorSum / total);
    const r2 = totalVariance === 0 ? 0 : 1 - squaredErrorSum / totalVariance;
    return {
      mode,
      total,
      mae,
      rmse,
      r2,
      classCount: 0,
      classLabels: [],
      confusionMatrix: [],
    };
  }

  const classCount = Math.max(activeDatasetContext?.classLabels?.length ?? 0, outputNodeCount, 2);
  const total = evaluated.length;
  const confusionMatrix = Array.from({ length: classCount }, () => Array(classCount).fill(0));
  const classLabels = Array.from({ length: classCount }, (_, classIndex) => getClassLabel(classIndex));
  let correct = 0;
  for (const item of evaluated) {
    const predictedClass = normalizeClassIndex(item.prediction.classIndex, classCount);
    const actualClass = normalizeClassIndex(item.sample.targetClass, classCount);
    confusionMatrix[actualClass][predictedClass] += 1;
    if (predictedClass === actualClass) {
      correct += 1;
    }
  }
  const accuracy = total === 0 ? 0 : correct / total;

  if (classCount <= 2) {
    let tp = 0;
    let fp = 0;
    let fn = 0;
    for (const item of evaluated) {
      const predicted = item.prediction.classIndex;
      const actual = item.sample.targetClass;
      if (predicted === 1 && actual === 1) {
        tp += 1;
      } else if (predicted === 1 && actual === 0) {
        fp += 1;
      } else if (predicted === 0 && actual === 1) {
        fn += 1;
      }
    }
    const precision = tp + fp === 0 ? 0 : tp / (tp + fp);
    const recall = tp + fn === 0 ? 0 : tp / (tp + fn);
    const f1 = precision + recall === 0 ? 0 : (2 * precision * recall) / (precision + recall);
    return {
      mode,
      total,
      correct,
      accuracy,
      precision,
      recall,
      f1,
      classCount,
      classLabels,
      confusionMatrix,
    };
  }

  let precisionSum = 0;
  let recallSum = 0;
  let f1Sum = 0;
  for (let classIndex = 0; classIndex < classCount; classIndex += 1) {
    let tp = 0;
    let fp = 0;
    let fn = 0;
    for (const item of evaluated) {
      const predicted = item.prediction.classIndex;
      const actual = item.sample.targetClass;
      if (predicted === classIndex && actual === classIndex) {
        tp += 1;
      } else if (predicted === classIndex && actual !== classIndex) {
        fp += 1;
      } else if (predicted !== classIndex && actual === classIndex) {
        fn += 1;
      }
    }
    const precision = tp + fp === 0 ? 0 : tp / (tp + fp);
    const recall = tp + fn === 0 ? 0 : tp / (tp + fn);
    const f1 = precision + recall === 0 ? 0 : (2 * precision * recall) / (precision + recall);
    precisionSum += precision;
    recallSum += recall;
    f1Sum += f1;
  }
  const precision = classCount === 0 ? 0 : precisionSum / classCount;
  const recall = classCount === 0 ? 0 : recallSum / classCount;
  const f1 = classCount === 0 ? 0 : f1Sum / classCount;

  return {
    mode,
    total,
    correct,
    accuracy,
    precision,
    recall,
    f1,
    classCount,
    classLabels,
    confusionMatrix,
  };
}

function refreshConfusionMatrix(summary) {
  if (!confusionMatrixCard || !confusionMatrixTable || !confusionMatrixEmpty) {
    return;
  }

  const isApplicable = summary.mode !== TASK_TYPE_REGRESSION;
  confusionMatrixCard.classList.toggle("dock-hidden", !isApplicable);
  if (!isApplicable) {
    confusionMatrixTable.innerHTML = "";
    confusionMatrixEmpty.textContent = "";
    return;
  }

  const matrix = Array.isArray(summary.confusionMatrix) ? summary.confusionMatrix : [];
  const classCount = Number.isFinite(summary.classCount) ? Math.max(0, summary.classCount) : matrix.length;
  const hasMatrix = classCount > 0 && matrix.length === classCount && summary.total > 0;

  if (!hasMatrix) {
    confusionMatrixTable.innerHTML = "";
    confusionMatrixEmpty.textContent = "Run inference to populate the matrix.";
    confusionMatrixEmpty.style.display = "";
    return;
  }

  confusionMatrixEmpty.style.display = "none";
  renderConfusionMatrixTable(
    confusionMatrixTable,
    matrix,
    Array.isArray(summary.classLabels) ? summary.classLabels : [],
  );
}

function renderConfusionMatrixTable(tableEl, matrix, classLabels) {
  tableEl.innerHTML = "";
  const classCount = matrix.length;
  const columnTotals = Array(classCount).fill(0);
  const rowTotals = Array(classCount).fill(0);
  let grandTotal = 0;
  let maxCellCount = 0;

  for (let actualIndex = 0; actualIndex < classCount; actualIndex += 1) {
    for (let predictedIndex = 0; predictedIndex < classCount; predictedIndex += 1) {
      const cellValue = Number.isFinite(matrix[actualIndex]?.[predictedIndex]) ? matrix[actualIndex][predictedIndex] : 0;
      rowTotals[actualIndex] += cellValue;
      columnTotals[predictedIndex] += cellValue;
      grandTotal += cellValue;
      if (cellValue > maxCellCount) {
        maxCellCount = cellValue;
      }
    }
  }

  const thead = document.createElement("thead");
  const headerRow = document.createElement("tr");
  const corner = document.createElement("th");
  corner.textContent = "Actual \\ Predicted";
  headerRow.appendChild(corner);

  for (let predictedIndex = 0; predictedIndex < classCount; predictedIndex += 1) {
    const th = document.createElement("th");
    th.textContent = classLabels[predictedIndex] ?? String(predictedIndex);
    headerRow.appendChild(th);
  }
  const totalHead = document.createElement("th");
  totalHead.className = "total-cell";
  totalHead.textContent = "Total";
  headerRow.appendChild(totalHead);
  thead.appendChild(headerRow);
  tableEl.appendChild(thead);

  const tbody = document.createElement("tbody");
  for (let actualIndex = 0; actualIndex < classCount; actualIndex += 1) {
    const row = document.createElement("tr");
    const rowLabel = document.createElement("th");
    rowLabel.textContent = classLabels[actualIndex] ?? String(actualIndex);
    row.appendChild(rowLabel);

    for (let predictedIndex = 0; predictedIndex < classCount; predictedIndex += 1) {
      const count = Number.isFinite(matrix[actualIndex]?.[predictedIndex]) ? matrix[actualIndex][predictedIndex] : 0;
      const intensity = maxCellCount === 0 ? 0 : count / maxCellCount;
      const td = document.createElement("td");
      td.className = actualIndex === predictedIndex ? "matrix-cell diagonal" : "matrix-cell";
      td.style.setProperty("--cell-heat", (0.12 + intensity * 0.72).toFixed(3));
      td.textContent = String(count);
      row.appendChild(td);
    }

    const totalCell = document.createElement("td");
    totalCell.className = "total-cell";
    totalCell.textContent = String(rowTotals[actualIndex]);
    row.appendChild(totalCell);
    tbody.appendChild(row);
  }
  tableEl.appendChild(tbody);

  const tfoot = document.createElement("tfoot");
  const totalRow = document.createElement("tr");
  const totalLabelCell = document.createElement("th");
  totalLabelCell.className = "total-cell";
  totalLabelCell.textContent = "Total";
  totalRow.appendChild(totalLabelCell);
  for (let predictedIndex = 0; predictedIndex < classCount; predictedIndex += 1) {
    const td = document.createElement("td");
    td.className = "total-cell";
    td.textContent = String(columnTotals[predictedIndex]);
    totalRow.appendChild(td);
  }
  const grandTotalCell = document.createElement("td");
  grandTotalCell.className = "total-cell";
  grandTotalCell.textContent = String(grandTotal);
  totalRow.appendChild(grandTotalCell);
  tfoot.appendChild(totalRow);
  tableEl.appendChild(tfoot);
}

function normalizeClassIndex(value, classCount) {
  const parsed = Number.parseInt(String(value), 10);
  if (!Number.isFinite(parsed)) {
    return 0;
  }
  return Math.max(0, Math.min(classCount - 1, parsed));
}

function buildPredictionFromOutput(outputVector) {
  const mode = getTaskType();
  if (mode === TASK_TYPE_REGRESSION) {
    const normalizedValue = Number.isFinite(outputVector?.[0]) ? outputVector[0] : 0;
    const rawValue = unscaleValue(normalizedValue, activeDatasetContext?.targetScale);
    return {
      type: TASK_TYPE_REGRESSION,
      normalizedValue,
      rawValue,
      classIndex: null,
    };
  }

  if (mode === TASK_TYPE_MULTICLASS) {
    const values = Array.isArray(outputVector) ? outputVector : [];
    let classIndex = 0;
    let best = values[0] ?? Number.NEGATIVE_INFINITY;
    for (let i = 1; i < values.length; i += 1) {
      if (values[i] > best) {
        best = values[i];
        classIndex = i;
      }
    }
    return { type: TASK_TYPE_MULTICLASS, classIndex, score: best };
  }

  const score = Number.isFinite(outputVector?.[0]) ? outputVector[0] : 0;
  const classIndex = score >= 0.5 ? 1 : 0;
  return { type: TASK_TYPE_BINARY, classIndex, score };
}

function getClassLabel(classIndex) {
  if (!activeDatasetContext?.classLabels?.length) {
    return String(classIndex);
  }
  return activeDatasetContext.classLabels[classIndex] ?? String(classIndex);
}

function describeTargetValue(sample) {
  const mode = getTaskType();
  if (mode === TASK_TYPE_REGRESSION) {
    return formatCurrency(sample.targetRawValue);
  }
  return getClassLabel(sample.targetClass ?? 0);
}

function describeDecisionValue(outputVector) {
  const prediction = buildPredictionFromOutput(outputVector);
  if (prediction.type === TASK_TYPE_REGRESSION) {
    return formatCurrency(prediction.rawValue);
  }
  return getClassLabel(prediction.classIndex ?? 0);
}

function formatCurrency(value) {
  if (!Number.isFinite(value)) {
    return "--";
  }
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0,
  }).format(value);
}

function formatNumeric(value) {
  if (!Number.isFinite(value)) {
    return "--";
  }
  return Number(value).toFixed(3);
}

function formatPct(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function setBusy(next) {
  isBusy = next;
  inferenceBtn.disabled = next;
  trainBtn.disabled = next;
  inferOneBtn.disabled = next;
  trainOneBtn.disabled = next;
  inferLayerBtn.disabled = next;
  trainLayerBtn.disabled = next;
  epochInput.disabled = next;
  speedSelect.disabled = next;
  learningRateSelect.disabled = next;
  if (datasetSelect) {
    datasetSelect.disabled = next;
  }
  if (dataAmountSelect) {
    dataAmountSelect.disabled = next;
  }
  if (testSplitSelect) {
    testSplitSelect.disabled = next;
  }
  resetInferenceBtn.disabled = next;
  stopBtn.disabled = !next;
  updateArchitectureInputsDisabled(next);
  syncOutputActivationControlState();
  syncNodeGlowMode();
}

function syncNodeGlowMode() {
  const speedLevel = getSpeedLevel();
  const isManualLayerStepActive = Boolean(trainLayerState || inferLayerState);
  const useLayerOnlyGlow = isManualLayerStepActive || (isBusy && speedLevel !== MAX_SPEED_LEVEL);
  document.body.classList.toggle("layer-glow-mode", useLayerOnlyGlow);
}

function recordInferenceResult(sample, output, shouldRefresh = true) {
  if (inferenceResultsRevision !== modelRevision) {
    inferenceResultsBySampleId = new Map();
    inferenceResultsRevision = modelRevision;
  }
  inferenceResultsBySampleId.set(sample.id, buildPredictionFromOutput(output));
  if (shouldRefresh) {
    refreshInferenceResults();
  }
}

function clearInferenceResults() {
  inferenceResultsBySampleId = new Map();
  inferenceResultsRevision = null;
  refreshInferenceResults();
}

function getMaxAbsWeight() {
  let maxAbs = 0;
  for (let l = 0; l < weights.length; l += 1) {
    for (let i = 0; i < weights[l].length; i += 1) {
      for (let j = 0; j < weights[l][i].length; j += 1) {
        const absValue = Math.abs(weights[l][i][j]);
        if (absValue > maxAbs) {
          maxAbs = absValue;
        }
      }
    }
  }
  return Math.max(maxAbs, 0.01);
}

function updateWeightSlider(layerIndex, inputIndex, outputIndex, value, maxAbsWeight) {
  const slider = weightSliderEls[layerIndex]?.[inputIndex]?.[outputIndex];
  const fill = weightSliderFillEls[layerIndex]?.[inputIndex]?.[outputIndex];
  const label = weightSliderLabelEls[layerIndex]?.[inputIndex]?.[outputIndex];
  const valueEl = weightSliderValueEls[layerIndex]?.[inputIndex]?.[outputIndex];
  if (!fill) {
    return;
  }

  const ratio = Math.min(Math.abs(value) / maxAbsWeight, 1);
  fill.style.height = `${ratio * 50}%`;

  if (value >= 0) {
    fill.classList.add("positive");
    fill.classList.remove("negative");
    fill.style.top = "";
    fill.style.bottom = "50%";
  } else {
    fill.classList.add("negative");
    fill.classList.remove("positive");
    fill.style.bottom = "";
    fill.style.top = "50%";
  }

  if (label) {
    label.title = `${wFormat(value)}`;
  }
  if (valueEl && slider?.classList.contains("linked-hover")) {
    valueEl.textContent = wFormat(value);
  }
}

function beginRun() {
  trainLayerState = null;
  inferLayerState = null;
  stopRequested = false;
  clearGraphProgress();
  setBusy(true);
}

function clearGraphProgress() {
  setGraphProgress({
    epochCurrent: Math.max(0, runCount),
    epochTotal: getConfiguredEpochTotal(),
    sampleCurrent: 0,
    sampleTotal: getDefaultSampleTotal(),
    stepCurrent: null,
    stepTotal: null,
  });
}

function setGraphProgressTrainingBatch(epochCurrent, epochTotal, sampleCurrent, sampleTotal) {
  setGraphProgress({
    epochCurrent,
    epochTotal,
    sampleCurrent,
    sampleTotal,
    stepCurrent: null,
    stepTotal: null,
  });
}

function setGraphProgressInferenceBatch(sampleCurrent, sampleTotal) {
  setGraphProgress({
    epochCurrent: Math.max(0, runCount),
    epochTotal: getConfiguredEpochTotal(),
    sampleCurrent,
    sampleTotal,
    stepCurrent: null,
    stepTotal: null,
  });
}

function setGraphProgressSingleSample(sampleCurrent, sampleTotal) {
  setGraphProgress({
    epochCurrent: Math.max(0, runCount),
    epochTotal: getConfiguredEpochTotal(),
    sampleCurrent,
    sampleTotal,
    stepCurrent: null,
    stepTotal: null,
  });
}

function setGraphProgressLayerStep(sampleCurrent, sampleTotal, stepCurrent, stepTotal) {
  setGraphProgress({
    epochCurrent: Math.max(0, runCount),
    epochTotal: getConfiguredEpochTotal(),
    sampleCurrent,
    sampleTotal,
    stepCurrent,
    stepTotal,
  });
}

function setGraphProgress(state) {
  if (!graphProgress || !overlayEpochProgress || !overlaySampleProgress || !overlayStepProgress) {
    return;
  }
  overlayEpochProgress.textContent = formatProgressValue(state.epochCurrent, state.epochTotal);
  overlaySampleProgress.textContent = formatProgressValue(state.sampleCurrent, state.sampleTotal);
  const showStep = Number.isFinite(state.stepTotal) && state.stepTotal > 0 && Number.isFinite(state.stepCurrent);
  if (overlayStepRow) {
    overlayStepRow.style.display = showStep ? "flex" : "none";
  }
  overlayStepProgress.textContent = showStep ? formatProgressValue(state.stepCurrent, state.stepTotal) : "--";
  alignGraphProgressToSimulationArea();
}

function formatProgressValue(current, total) {
  const safeTotal = Number.isFinite(total) ? Math.max(0, Math.floor(total)) : 0;
  const rawCurrent = Number.isFinite(current) ? Math.max(0, Math.floor(current)) : 0;
  const safeCurrent = safeTotal === 0 ? rawCurrent : Math.min(rawCurrent, safeTotal);
  return `${safeCurrent}/${safeTotal}`;
}

function getConfiguredEpochTotal() {
  const parsed = Number.parseInt(epochInput?.value ?? "1", 10);
  if (!Number.isFinite(parsed) || parsed < 1) {
    return 1;
  }
  return Math.min(parsed, MAX_EPOCH_COUNT);
}

function getDefaultSampleTotal() {
  return Math.max(0, trainSamples.length);
}

function initializeGraphProgress() {
  clearGraphProgress();
  alignGraphProgressToSimulationArea();
}

function setRunStatus(message) {
  const detail = normalizeRunStatusDetail(message);
  const simple = simplifyRunStatus(detail);
  runStatusMetric.textContent = simple;
  if (runStatusTooltip) {
    runStatusTooltip.textContent = detail;
  }
  if (runStatusCard) {
    runStatusCard.removeAttribute("title");
    runStatusCard.setAttribute("aria-label", `Run status: ${simple}. ${detail}`);
  }
}

function normalizeRunStatusDetail(message) {
  const text = String(message ?? "").trim();
  return text.length === 0 ? "Idle" : text;
}

function simplifyRunStatus(message) {
  const normalized = message.toLowerCase();

  if (normalized.includes("dataset load failed")) {
    return "Load Failed";
  }
  if (normalized.includes("loading dataset")) {
    return "Loading Data";
  }
  if (normalized.includes("no dataset samples")) {
    return "No Samples";
  }
  if (normalized.includes("stopping")) {
    return "Stopping";
  }
  if (normalized.includes("training complete")) {
    return "Training Done";
  }
  if (normalized.includes("inference complete")) {
    return "Inference Done";
  }
  if (normalized.includes("training stopped")) {
    return "Training Stopped";
  }
  if (normalized.includes("inference stopped")) {
    return "Inference Stopped";
  }
  if (
    normalized.includes("training") ||
    normalized.includes("train layer") ||
    normalized.includes("adjusted")
  ) {
    return "Training";
  }
  if (normalized.includes("inference") || normalized.includes("infer")) {
    return "Inferencing";
  }
  if (normalized.includes("randomized")) {
    return "Randomized";
  }
  if (normalized.includes("reset")) {
    return "Reset";
  }
  if (normalized.includes("enabled")) {
    return "Enabled";
  }
  if (normalized.includes("disabled") || normalized.includes("hidden")) {
    return "Hidden";
  }
  if (normalized.includes("collapsed")) {
    return "Collapsed";
  }
  if (normalized.includes("expanded")) {
    return "Expanded";
  }
  if (normalized === "idle" || normalized.includes("idle")) {
    return "Idle";
  }
  return "Working";
}

function wireInputNodeHoverInteractions() {
  for (let layerIndex = 0; layerIndex < nodeEls.length; layerIndex += 1) {
    const nodes = nodeEls[layerIndex] ?? [];
    for (let nodeIndex = 0; nodeIndex < nodes.length; nodeIndex += 1) {
      const node = nodes[nodeIndex];
      node.style.cursor = "pointer";
      node.addEventListener("mouseenter", () => handleNodeHoverEnter(layerIndex, nodeIndex));
      node.addEventListener("mousemove", () => handleNodeHoverMove(layerIndex, nodeIndex));
      node.addEventListener("mouseleave", () => handleNodeHoverLeave(layerIndex, nodeIndex));
    }
  }
}

function handleNodeHoverEnter(layerIndex, nodeIndex) {
  hoveredNodeInfo = { layerIndex, nodeIndex };
  refreshHoveredNodeCard();
  startHoverAutoRefresh();
}

function handleNodeHoverMove(layerIndex, nodeIndex) {
  if (!hoveredNodeInfo || hoveredNodeInfo.layerIndex !== layerIndex || hoveredNodeInfo.nodeIndex !== nodeIndex) {
    hoveredNodeInfo = { layerIndex, nodeIndex };
  }
  refreshHoveredNodeCard();
}

function handleNodeHoverLeave(layerIndex, nodeIndex) {
  if (!hoveredNodeInfo) {
    return;
  }
  if (hoveredNodeInfo.layerIndex !== layerIndex || hoveredNodeInfo.nodeIndex !== nodeIndex) {
    return;
  }
  hideInputHoverCard();
}

function refreshHoveredNodeCard() {
  if (!hoveredNodeInfo) {
    return;
  }
  const { layerIndex, nodeIndex } = hoveredNodeInfo;
  if (layerIndex === 0) {
    showInputHoverCard(nodeIndex);
    return;
  }
  showNetworkNodeHoverCard(layerIndex, nodeIndex);
}

function startHoverAutoRefresh() {
  if (hoverRefreshIntervalId !== null) {
    return;
  }
  hoverRefreshIntervalId = window.setInterval(() => {
    if (!hoveredNodeInfo) {
      stopHoverAutoRefresh();
      return;
    }
    refreshHoveredNodeCard();
  }, HOVER_REFRESH_MS);
}

function stopHoverAutoRefresh() {
  if (hoverRefreshIntervalId === null) {
    return;
  }
  window.clearInterval(hoverRefreshIntervalId);
  hoverRefreshIntervalId = null;
}

function showInputHoverCard(inputIndex) {
  if (!activeSample || !nodeEls[0]?.[inputIndex]) {
    return;
  }

  const feature = getInputFeatureDetails(activeSample, inputIndex);
  setHoverCardContent({
    title: feature.name,
    rows: [
      { label: "Original", value: feature.raw },
      { label: "Normalized Input", value: feature.node },
    ],
  });
  showHoverCardForNode(0, inputIndex);
}

function showNetworkNodeHoverCard(layerIndex, nodeIndex) {
  if (!activeSample || !nodeEls[layerIndex]?.[nodeIndex]) {
    return;
  }

  const details = getNetworkNodeComputationDetails(activeSample, layerIndex, nodeIndex);
  if (!details) {
    return;
  }

  setHoverCardContent({
    title: getHoverNodeTitle(layerIndex, nodeIndex),
    rows: [
      { label: "Before Activation", value: details.beforeActivation },
      { label: "Activation Function", value: details.activationFunctionName },
      { label: "After Activation", value: details.afterActivation },
    ],
  });
  showHoverCardForNode(layerIndex, nodeIndex);
}

function getHoverNodeTitle(layerIndex, nodeIndex) {
  if (layerIndex !== layers.length - 1) {
    return `${getLayerLabel(layerIndex)} Node ${nodeIndex + 1}`;
  }
  return getOutputNodeTitle(nodeIndex);
}

function getOutputNodeTitle(nodeIndex) {
  if (!activeDatasetContext) {
    return `Output Node ${nodeIndex + 1}`;
  }

  if (activeDatasetContext.taskType === TASK_TYPE_REGRESSION) {
    return activeDatasetContext.targetName ?? `Output Node ${nodeIndex + 1}`;
  }

  if (activeDatasetContext.taskType === TASK_TYPE_BINARY) {
    const positiveLabel = activeDatasetContext.classLabels?.[1];
    if (positiveLabel) {
      return `${activeDatasetContext.targetName}: ${positiveLabel}`;
    }
    return activeDatasetContext.targetName ?? `Output Node ${nodeIndex + 1}`;
  }

  if (activeDatasetContext.taskType === TASK_TYPE_MULTICLASS) {
    const classLabel = activeDatasetContext.classLabels?.[nodeIndex];
    if (classLabel) {
      return `${activeDatasetContext.targetName}: ${classLabel}`;
    }
  }

  return `Output Node ${nodeIndex + 1}`;
}

function setHoverCardContent(details) {
  if (!inputHoverCard) {
    return;
  }
  hoverFeatureName.textContent = details.title;

  const labels = [hoverLabelOne, hoverLabelTwo, hoverLabelThree, hoverLabelFour];
  const values = [hoverValueOne, hoverValueTwo, hoverValueThree, hoverValueFour];
  const rows = [hoverRowOne, hoverRowTwo, hoverRowThree, hoverRowFour];

  for (let i = 0; i < rows.length; i += 1) {
    const row = rows[i];
    const next = details.rows?.[i];
    if (!row || !labels[i] || !values[i]) {
      continue;
    }

    if (!next) {
      row.style.display = "none";
      continue;
    }

    row.style.display = "flex";
    labels[i].textContent = next.label;
    values[i].textContent = next.value;
  }
}

function showHoverCardForNode(layerIndex, nodeIndex) {
  if (!inputHoverCard || !nodeEls[layerIndex]?.[nodeIndex]) {
    return;
  }
  inputHoverCard.classList.add("visible");
  inputHoverCard.setAttribute("aria-hidden", "false");

  const nodeRect = nodeEls[layerIndex][nodeIndex].getBoundingClientRect();
  const panelRect = (simulationStage ?? svg.closest(".network-panel")).getBoundingClientRect();
  let left = nodeRect.right - panelRect.left + 12;
  let top = nodeRect.top - panelRect.top - 8;

  const cardRect = inputHoverCard.getBoundingClientRect();
  const cardWidth = cardRect.width || 220;
  const cardHeight = cardRect.height || 112;
  const maxLeft = panelRect.width - cardWidth - 10;
  const maxTop = panelRect.height - cardHeight - 10;
  left = Math.max(10, Math.min(left, maxLeft));
  top = Math.max(10, Math.min(top, maxTop));

  inputHoverCard.style.left = `${left}px`;
  inputHoverCard.style.top = `${top}px`;
}

function hideInputHoverCard() {
  hoveredNodeInfo = null;
  stopHoverAutoRefresh();
  if (!inputHoverCard) {
    return;
  }
  inputHoverCard.classList.remove("visible");
  inputHoverCard.setAttribute("aria-hidden", "true");
}

function getNetworkNodeComputationDetails(sample, layerIndex, nodeIndex) {
  if (layerIndex <= 0) {
    return null;
  }
  const pass = forwardPass(sample.input);
  const pre = pass.zValues[layerIndex - 1]?.[nodeIndex];
  const post = pass.activations[layerIndex]?.[nodeIndex];
  const bias = biases[layerIndex - 1]?.[nodeIndex];
  if (!Number.isFinite(pre) || !Number.isFinite(post) || !Number.isFinite(bias)) {
    return null;
  }
  const beforeActivation = pre - bias;
  const activationName = getLayerActivationLabel(getLayerActivationForConnection(layerIndex - 1, weights.length));
  return {
    beforeActivation: aFormat(beforeActivation),
    activationFunctionName: activationName,
    afterActivation: aFormat(post),
  };
}

function getInputFeatureDetails(sample, inputIndex) {
  let rawMap;
  if (activeDatasetContext?.taskType === TASK_TYPE_MULTICLASS) {
    rawMap = [
      { name: "Sepal Length", raw: String(sample.row.sepalLength), node: aFormat(sample.input[0]) },
      { name: "Sepal Width", raw: String(sample.row.sepalWidth), node: aFormat(sample.input[1]) },
      { name: "Petal Length", raw: String(sample.row.petalLength), node: aFormat(sample.input[2]) },
      { name: "Petal Width", raw: String(sample.row.petalWidth), node: aFormat(sample.input[3]) },
    ];
  } else if (activeDatasetContext?.taskType === TASK_TYPE_REGRESSION) {
    rawMap = [
      { name: "Sq Ft", raw: String(sample.row.grLivArea), node: aFormat(sample.input[0]) },
      { name: "Bedrooms", raw: String(sample.row.bedroomAbvGr), node: aFormat(sample.input[1]) },
      { name: "Bathrooms", raw: String(sample.row.fullBath), node: aFormat(sample.input[2]) },
      { name: "Central Air", raw: sample.row.centralAir === "Y" ? "Yes" : "No", node: aFormat(sample.input[3]) },
      { name: "Paved Drive", raw: sample.row.pavedDrive === "Y" ? "Yes" : "No", node: aFormat(sample.input[4]) },
    ];
  } else {
    rawMap = [
      {
        name: "Credit History",
        raw: sample.row.creditHistory === 1 ? "Yes" : "No",
        node: aFormat(sample.input[0]),
      },
      {
        name: "Marital Status",
        raw: sample.row.married === "Y" ? "Married" : "Not Married",
        node: aFormat(sample.input[1]),
      },
      {
        name: "Education",
        raw: sample.row.education,
        node: aFormat(sample.input[2]),
      },
      {
        name: "Applicant Income",
        raw: String(sample.row.applicantIncome),
        node: aFormat(sample.input[3]),
      },
      {
        name: "Loan Amount",
        raw: String(sample.row.loanAmount),
        node: aFormat(sample.input[4]),
      },
    ];
  }

  return rawMap[inputIndex] ?? { name: "--", raw: "--", node: "--" };
}

function alignGraphBadgesToOutputNode() {
  if (!graphBadges) {
    return;
  }
  graphBadges.style.left = "";
  graphBadges.style.right = "";
  graphBadges.style.top = "";
  avoidGraphBadgeOutputOverlap();
}

function initializeAccuracyChart() {
  if (!accuracyCanvas || !accuracyCurrentMetric || !lossCurrentMetric) {
    return;
  }
  accuracyCanvas.addEventListener("pointermove", handleAccuracyChartPointerMove);
  accuracyCanvas.addEventListener("pointerleave", handleAccuracyChartPointerLeave);
  accuracyCanvas.addEventListener("pointercancel", handleAccuracyChartPointerLeave);
  accuracyCanvas.addEventListener("pointerdown", handleAccuracyChartPointerMove);
  resizeAccuracyCanvas();
  updateAccuracyLossMetrics();
  renderAccuracyChart();
}

function recordTrainingEpochMetrics(epoch, accuracy, loss) {
  const nextEpoch = Number.isFinite(epoch) ? Math.max(0, Math.floor(epoch)) : 0;
  const nextAccuracy = Number.isFinite(accuracy) ? Math.max(0, Math.min(1, accuracy)) : null;
  const nextLoss = Number.isFinite(loss) ? Math.max(0, loss) : 0;
  trainingEpochHistory.push({
    epoch: nextEpoch,
    accuracy: nextAccuracy,
    loss: nextLoss,
  });

  if (trainingEpochHistory.length > ACCURACY_HISTORY_LIMIT) {
    trainingEpochHistory.splice(0, trainingEpochHistory.length - ACCURACY_HISTORY_LIMIT);
  }

  updateAccuracyLossMetrics();
  scheduleAccuracyChartRender();
}

function clearTrainingEpochHistory() {
  trainingEpochHistory = [];
  accuracyLossHoverIndex = null;
  accuracyChartGeometry = null;
  hideAccuracyChartTooltip();
  updateAccuracyLossMetrics();
  scheduleAccuracyChartRender();
}

function updateAccuracyLossMetrics() {
  if (!accuracyCurrentMetric || !lossCurrentMetric) {
    return;
  }

  if (trainingEpochHistory.length === 0) {
    accuracyCurrentMetric.textContent = "--";
    lossCurrentMetric.textContent = "--";
    return;
  }

  const latest = trainingEpochHistory.at(-1);
  accuracyCurrentMetric.textContent = latest.accuracy === null ? "--" : formatPct(latest.accuracy);
  lossCurrentMetric.textContent = formatLoss(latest.loss);
}

function scheduleAccuracyChartRender() {
  if (!accuracyCanvas) {
    return;
  }

  if (accuracyDrawRaf !== null) {
    return;
  }
  accuracyDrawRaf = window.requestAnimationFrame(() => {
    accuracyDrawRaf = null;
    renderAccuracyChart();
  });
}

function renderAccuracyChart() {
  if (!accuracyCanvas) {
    return;
  }

  const ctx = accuracyCanvas.getContext("2d");
  const width = accuracyCanvas.clientWidth;
  const height = accuracyCanvas.clientHeight;
  if (!ctx || width === 0 || height === 0) {
    accuracyChartGeometry = null;
    hideAccuracyChartTooltip();
    return;
  }

  accuracyChartGeometry = null;
  ctx.clearRect(0, 0, width, height);

  const padTop = 14;
  const padRight = 12;
  const padBottom = 24;
  const padLeft = 42;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  if (plotW <= 0 || plotH <= 0) {
    hideAccuracyChartTooltip();
    return;
  }

  if (trainingEpochHistory.length === 0) {
    ctx.fillStyle = "rgba(173, 205, 228, 0.55)";
    ctx.font = "12px \"IBM Plex Mono\"";
    ctx.textAlign = "center";
    ctx.fillText("No training data yet", width / 2, height / 2 + 4);
    hideAccuracyChartTooltip();
    return;
  }

  const maxVisiblePoints = Math.max(2, Math.floor(plotW / 10));
  const startIndex = Math.max(0, trainingEpochHistory.length - maxVisiblePoints);
  const plotted =
    trainingEpochHistory.length > maxVisiblePoints
      ? trainingEpochHistory.slice(-maxVisiblePoints)
      : trainingEpochHistory.slice();

  const hasAccuracySeries = plotted.some((entry) => entry.accuracy !== null);
  const plottedValues = [];
  for (const entry of plotted) {
    plottedValues.push(entry.loss);
    if (entry.accuracy !== null) {
      plottedValues.push(entry.accuracy);
    }
  }

  let minValue = Math.min(...plottedValues);
  let maxValue = Math.max(...plottedValues);
  if (Math.abs(maxValue - minValue) < 0.000001) {
    maxValue += 0.02;
    minValue = Math.max(0, minValue - 0.02);
  } else {
    const padding = (maxValue - minValue) * 0.12;
    maxValue += padding;
    minValue = Math.max(0, minValue - padding);
  }
  if (maxValue - minValue < 0.02) {
    maxValue += 0.01;
    minValue = Math.max(0, minValue - 0.01);
  }

  const xStep = plotted.length <= 1 ? 0 : plotW / (plotted.length - 1);
  const yFor = (value) => padTop + ((maxValue - value) / (maxValue - minValue)) * plotH;
  const points = plotted.map((entry, index) => ({
    x: padLeft + xStep * index,
    lossY: yFor(entry.loss),
    accuracyY: entry.accuracy === null ? null : yFor(entry.accuracy),
    entry,
  }));

  accuracyChartGeometry = {
    startIndex,
    padLeft,
    plotW,
    points,
  };

  ctx.strokeStyle = "rgba(173, 205, 228, 0.16)";
  ctx.fillStyle = "rgba(173, 205, 228, 0.72)";
  ctx.font = "10px \"IBM Plex Mono\"";
  ctx.textAlign = "left";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i += 1) {
    const fraction = i / 4;
    const value = maxValue - fraction * (maxValue - minValue);
    const y = yFor(value);
    ctx.beginPath();
    ctx.moveTo(padLeft, y);
    ctx.lineTo(width - padRight, y);
    ctx.stroke();
    ctx.fillText(formatLoss(value), 6, y + 3);
  }

  const tickCount = Math.min(6, Math.max(2, plotted.length));
  for (let i = 0; i < tickCount; i += 1) {
    const ratio = tickCount === 1 ? 0 : i / (tickCount - 1);
    const pointIndex = Math.min(plotted.length - 1, Math.round(ratio * (plotted.length - 1)));
    const point = points[pointIndex];
    if (!point) {
      continue;
    }
    ctx.fillStyle = "rgba(173, 205, 228, 0.62)";
    ctx.textAlign = "center";
    ctx.fillText(String(point.entry.epoch), point.x, height - 7);
  }

  const lossFill = ctx.createLinearGradient(0, padTop, 0, height - padBottom);
  lossFill.addColorStop(0, "rgba(255, 157, 112, 0.28)");
  lossFill.addColorStop(1, "rgba(255, 157, 112, 0.02)");

  ctx.beginPath();
  for (let i = 0; i < points.length; i += 1) {
    const point = points[i];
    if (i === 0) {
      ctx.moveTo(point.x, point.lossY);
    } else {
      ctx.lineTo(point.x, point.lossY);
    }
  }
  ctx.lineTo(points.at(-1).x, height - padBottom);
  ctx.lineTo(points[0].x, height - padBottom);
  ctx.closePath();
  ctx.fillStyle = lossFill;
  ctx.fill();

  ctx.beginPath();
  for (let i = 0; i < points.length; i += 1) {
    const point = points[i];
    if (i === 0) {
      ctx.moveTo(point.x, point.lossY);
    } else {
      ctx.lineTo(point.x, point.lossY);
    }
  }
  ctx.strokeStyle = "#ff9d70";
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.beginPath();
  let hasAccuracySegment = false;
  for (let i = 0; i < points.length; i += 1) {
    const point = points[i];
    if (point.accuracyY === null) {
      hasAccuracySegment = false;
      continue;
    }
    if (!hasAccuracySegment) {
      ctx.moveTo(point.x, point.accuracyY);
      hasAccuracySegment = true;
    } else {
      ctx.lineTo(point.x, point.accuracyY);
    }
  }
  if (hasAccuracySeries) {
    ctx.strokeStyle = "#5fb2ff";
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  const lastPoint = points.at(-1);
  if (lastPoint) {
    ctx.beginPath();
    ctx.arc(lastPoint.x, lastPoint.lossY, 3, 0, Math.PI * 2);
    ctx.fillStyle = "#ffc9a5";
    ctx.fill();
  }
  let lastAccuracyPoint = null;
  for (let i = points.length - 1; i >= 0; i -= 1) {
    if (points[i].accuracyY !== null) {
      lastAccuracyPoint = points[i];
      break;
    }
  }
  if (lastAccuracyPoint) {
    ctx.beginPath();
    ctx.arc(lastAccuracyPoint.x, lastAccuracyPoint.accuracyY, 3, 0, Math.PI * 2);
    ctx.fillStyle = "#9fd8ff";
    ctx.fill();
  }

  if (accuracyLossHoverIndex !== null) {
    const localHoverIndex = accuracyLossHoverIndex - startIndex;
    const hoverPoint = points[localHoverIndex];
    if (hoverPoint) {
      ctx.strokeStyle = "rgba(255, 255, 255, 0.34)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hoverPoint.x, padTop);
      ctx.lineTo(hoverPoint.x, height - padBottom);
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(hoverPoint.x, hoverPoint.lossY, 4, 0, Math.PI * 2);
      ctx.fillStyle = "#ffd8bf";
      ctx.fill();

      if (hoverPoint.accuracyY !== null) {
        ctx.beginPath();
        ctx.arc(hoverPoint.x, hoverPoint.accuracyY, 4, 0, Math.PI * 2);
        ctx.fillStyle = "#bee5ff";
        ctx.fill();
      }
    } else {
      hideAccuracyChartTooltip();
    }
  }
}

function handleAccuracyChartPointerMove(event) {
  if (!accuracyCanvas || !accuracyChartGeometry || accuracyChartGeometry.points.length === 0) {
    return;
  }

  const rect = accuracyCanvas.getBoundingClientRect();
  if (!Number.isFinite(event.clientX)) {
    return;
  }

  const x = event.clientX - rect.left;
  const { points, startIndex, padLeft, plotW } = accuracyChartGeometry;
  const rawIndex = points.length <= 1 ? 0 : Math.round(((x - padLeft) / Math.max(plotW, 1)) * (points.length - 1));
  const localIndex = Math.max(0, Math.min(points.length - 1, rawIndex));
  const absoluteIndex = startIndex + localIndex;
  const hoverPoint = points[localIndex];
  if (!hoverPoint) {
    return;
  }

  const hasChanged = absoluteIndex !== accuracyLossHoverIndex;
  accuracyLossHoverIndex = absoluteIndex;
  updateAccuracyChartTooltip(hoverPoint);
  if (hasChanged) {
    scheduleAccuracyChartRender();
  }
}

function handleAccuracyChartPointerLeave() {
  if (accuracyLossHoverIndex !== null) {
    accuracyLossHoverIndex = null;
    scheduleAccuracyChartRender();
  }
  hideAccuracyChartTooltip();
}

function updateAccuracyChartTooltip(point) {
  if (!accuracyChartTooltip) {
    return;
  }
  const accuracyText =
    point.entry.accuracy === null ? null : `Accuracy: ${formatTooltipPct(point.entry.accuracy)}`;
  const lines = [`Epoch ${point.entry.epoch}`, `Loss: ${formatLoss(point.entry.loss)}`];
  if (accuracyText) {
    lines.splice(1, 0, accuracyText);
  }
  accuracyChartTooltip.innerHTML = lines.map((line) => `<div>${line}</div>`).join("");
  const anchorY = point.accuracyY === null ? point.lossY : Math.min(point.lossY, point.accuracyY);
  const minX = 16;
  const maxX = Math.max(minX, accuracyCanvas.clientWidth - 16);
  const clampedX = Math.max(minX, Math.min(maxX, point.x));
  const tooltipTop = Math.max(14, anchorY);
  accuracyChartTooltip.style.left = `${clampedX}px`;
  accuracyChartTooltip.style.top = `${tooltipTop}px`;
  accuracyChartTooltip.classList.add("visible");
  accuracyChartTooltip.setAttribute("aria-hidden", "false");
}

function hideAccuracyChartTooltip() {
  if (!accuracyChartTooltip) {
    return;
  }
  accuracyChartTooltip.classList.remove("visible");
  accuracyChartTooltip.setAttribute("aria-hidden", "true");
}

function computeSampleLoss(output, target) {
  if (!Array.isArray(output) || !Array.isArray(target)) {
    return 0;
  }
  const sampleLength = Math.min(output.length, target.length);
  if (sampleLength <= 0) {
    return 0;
  }
  const cleanOutput = [];
  const cleanTarget = [];
  for (let i = 0; i < sampleLength; i += 1) {
    cleanOutput.push(Number.isFinite(output[i]) ? output[i] : 0);
    cleanTarget.push(Number.isFinite(target[i]) ? target[i] : 0);
  }
  return mse(cleanOutput, cleanTarget);
}

function getPredictedClassIndex(output) {
  if (!Array.isArray(output) || output.length === 0) {
    return 0;
  }
  if (getTaskType() !== TASK_TYPE_MULTICLASS) {
    return (output[0] ?? 0) >= 0.5 ? 1 : 0;
  }
  let bestIndex = 0;
  let bestValue = output[0] ?? Number.NEGATIVE_INFINITY;
  for (let i = 1; i < output.length; i += 1) {
    const nextValue = output[i] ?? Number.NEGATIVE_INFINITY;
    if (nextValue > bestValue) {
      bestValue = nextValue;
      bestIndex = i;
    }
  }
  return bestIndex;
}

function getTargetClassIndex(target) {
  if (!Array.isArray(target) || target.length === 0) {
    return 0;
  }
  if (getTaskType() !== TASK_TYPE_MULTICLASS) {
    return (target[0] ?? 0) >= 0.5 ? 1 : 0;
  }
  let bestIndex = 0;
  let bestValue = target[0] ?? Number.NEGATIVE_INFINITY;
  for (let i = 1; i < target.length; i += 1) {
    const nextValue = target[i] ?? Number.NEGATIVE_INFINITY;
    if (nextValue > bestValue) {
      bestValue = nextValue;
      bestIndex = i;
    }
  }
  return bestIndex;
}

function formatLoss(value) {
  if (!Number.isFinite(value)) {
    return "--";
  }
  return Number(value).toFixed(4);
}

function formatTooltipPct(value) {
  if (!Number.isFinite(value)) {
    return "--";
  }
  return `${(value * 100).toFixed(2)}%`;
}

function resizeAccuracyCanvas() {
  if (!accuracyCanvas) {
    return;
  }

  const width = Math.max(1, Math.floor(accuracyCanvas.clientWidth));
  const height = Math.max(1, Math.floor(accuracyCanvas.clientHeight));
  const dpr = window.devicePixelRatio || 1;
  accuracyCanvas.width = Math.floor(width * dpr);
  accuracyCanvas.height = Math.floor(height * dpr);
  const ctx = accuracyCanvas.getContext("2d");
  if (ctx) {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  renderAccuracyChart();
}

function handleWindowResize() {
  alignGraphBadgesToOutputNode();
  alignGraphProgressToSimulationArea();
  resizeAccuracyCanvas();
}

function avoidGraphBadgeOutputOverlap() {
  if (!graphBadges || !svg) {
    return;
  }
  const layerLabels = svg.querySelectorAll(".layer-label");
  if (layerLabels.length === 0) {
    return;
  }
  const outputLabel = layerLabels[layerLabels.length - 1];
  outputLabel.style.transform = "";
  if (window.matchMedia("(max-width: 760px)").matches) {
    return;
  }
  const badgeRect = graphBadges.getBoundingClientRect();
  const outputRect = outputLabel.getBoundingClientRect();
  const overlapX = badgeRect.left < outputRect.right && badgeRect.right > outputRect.left;
  const overlapY = badgeRect.top < outputRect.bottom && badgeRect.bottom > outputRect.top;
  if (!overlapX || !overlapY) {
    return;
  }
  const pushDownPx = Math.ceil(badgeRect.bottom - outputRect.top + 8);
  if (pushDownPx > 0) {
    outputLabel.style.transform = `translateY(${pushDownPx}px)`;
  }
}

function initializeOverlayLayoutObserver() {
  if (!svg || typeof ResizeObserver === "undefined") {
    return;
  }
  const panelEl = simulationStage ?? svg.closest(".network-panel");
  if (!panelEl) {
    return;
  }
  const observer = new ResizeObserver(() => {
    alignGraphBadgesToOutputNode();
    alignGraphProgressToSimulationArea();
  });
  observer.observe(panelEl);
  observer.observe(svg);
}

function alignGraphProgressToSimulationArea() {
  if (!graphProgress || !svg) {
    return;
  }
  syncGraphOverlayCardSizing();
  const panelEl = simulationStage ?? svg.closest(".network-panel");
  if (!panelEl) {
    return;
  }
  const panelRect = panelEl.getBoundingClientRect();
  const svgRect = svg.getBoundingClientRect();
  if (window.matchMedia("(max-width: 760px)").matches) {
    const svgRightInset = panelRect.right - svgRect.right;
    const svgBottomInset = panelRect.bottom - svgRect.bottom;
    graphProgress.style.right = `${Math.max(8, Math.round(svgRightInset + 8))}px`;
    graphProgress.style.bottom = `${Math.max(12, Math.round(svgBottomInset + 8))}px`;
    return;
  }
  const badgesRect = graphBadges?.getBoundingClientRect();
  const horizontalInsetFromBadges =
    badgesRect && Number.isFinite(badgesRect.right)
      ? panelRect.right - badgesRect.right
      : panelRect.right - svgRect.right + 14;
  const topInsetFromBadges =
    badgesRect && Number.isFinite(badgesRect.top)
      ? badgesRect.top - panelRect.top
      : panelRect.bottom - svgRect.bottom + 14;
  const svgBottomInset = panelRect.bottom - svgRect.bottom + 14;
  const verticalInset = (topInsetFromBadges + svgBottomInset) / 2;
  graphProgress.style.right = `${Math.max(14, Math.round(horizontalInsetFromBadges))}px`;
  graphProgress.style.bottom = `${Math.max(14, Math.round(verticalInset))}px`;
}

function syncGraphOverlayCardSizing() {
  if (!graphProgress || !graphBadges) {
    return;
  }
  if (window.matchMedia("(max-width: 760px)").matches) {
    graphProgress.style.minWidth = "";
    graphProgress.style.width = "";
    return;
  }
  const badgesWidth = graphBadges.getBoundingClientRect().width;
  if (!Number.isFinite(badgesWidth) || badgesWidth <= 0) {
    return;
  }
  const lockedWidth = Math.ceil(badgesWidth);
  graphProgress.style.minWidth = `${lockedWidth}px`;
  graphProgress.style.width = `${lockedWidth}px`;
}

function finishRun() {
  stopRequested = false;
  setBusy(false);
  clearHighlights();
}

function handleStop(message) {
  setRunStatus(message);
  finishRun();
}

function getEpochCount() {
  const parsed = Number.parseInt(epochInput.value, 10);
  if (!Number.isFinite(parsed) || parsed < 1) {
    epochInput.value = "1";
    return 1;
  }
  if (parsed > MAX_EPOCH_COUNT) {
    epochInput.value = String(MAX_EPOCH_COUNT);
    return MAX_EPOCH_COUNT;
  }
  return parsed;
}

function getLearningRate() {
  const parsed = Number.parseFloat(learningRateSelect.value);
  if (!Number.isFinite(parsed) || parsed <= 0) {
    learningRateSelect.value = String(DEFAULT_LEARNING_RATE);
    return DEFAULT_LEARNING_RATE;
  }
  return parsed;
}

function getSpeedFactor(mode = "batch") {
  const level = getSpeedLevel();
  const batchMap = { 1: 3.1, 2: 2.2, 3: 1.45, 4: 0.85, 5: 0.45, 6: 0.011 };
  const singleMap = { 1: 2.55, 2: 1.95, 3: 1.35, 4: 0.95, 5: 0.65, 6: 0.016 };
  const activeMap = mode === "single" ? singleMap : batchMap;
  return activeMap[level] ?? activeMap[3];
}

function delayFor(baseMs, mode = "batch") {
  const level = getSpeedLevel();
  if (level === MAX_SPEED_LEVEL) {
    return 0;
  }
  const scaled = Math.round(baseMs * getSpeedFactor(mode));
  return scaled <= 0 ? 0 : Math.max(15, scaled);
}

function getSpeedLevel() {
  const parsed = Number.parseInt(speedSelect.value, 10);
  if (!Number.isFinite(parsed)) {
    return 3;
  }
  return Math.max(1, Math.min(MAX_SPEED_LEVEL, parsed));
}

function waitForPaintFrame() {
  return new Promise((resolve) => {
    window.requestAnimationFrame(() => resolve());
  });
}

async function yieldControlInterruptible(options = {}) {
  const { alignWithPaint = false } = options;
  if (stopRequested) {
    return false;
  }
  if (alignWithPaint) {
    await waitForPaintFrame();
  } else {
    await sleep(0);
  }
  return !stopRequested;
}

async function sleepInterruptible(ms) {
  let remaining = ms;
  while (remaining > 0) {
    if (stopRequested) {
      return false;
    }
    const tick = Math.min(35, remaining);
    await sleep(tick);
    remaining -= tick;
  }
  return true;
}

function mse(pred, target) {
  let total = 0;
  for (let i = 0; i < pred.length; i += 1) {
    const diff = pred[i] - target[i];
    total += diff * diff;
  }
  return total / pred.length;
}

function normalizeActivationName(value, fallback = DEFAULT_HIDDEN_ACTIVATION) {
  const match = OUTPUT_ACTIVATION_OPTIONS.find((option) => option.value === value);
  return match ? match.value : fallback;
}

function normalizeHiddenActivationName(value, fallback = DEFAULT_HIDDEN_ACTIVATION) {
  const match = ACTIVATION_OPTIONS.find((option) => option.value === value);
  return match ? match.value : fallback;
}

function getLayerActivationForConnection(connectionIndex, totalConnections) {
  if (connectionIndex >= totalConnections - 1) {
    return normalizeActivationName(outputLayerActivation, DEFAULT_OUTPUT_ACTIVATION);
  }
  return normalizeHiddenActivationName(hiddenLayerActivations[connectionIndex], DEFAULT_HIDDEN_ACTIVATION);
}

function getLayerActivationLabel(activationName) {
  const match = OUTPUT_ACTIVATION_OPTIONS.find((option) => option.value === activationName);
  return match ? match.label : activationName;
}

function activate(x, activationName) {
  if (activationName === "relu") {
    return Math.max(0, x);
  }
  if (activationName === "tanh") {
    return Math.tanh(x);
  }
  if (activationName === "linear") {
    return x;
  }
  if (activationName === "softmax") {
    return x;
  }
  return sigmoid(x);
}

function activationPrimeFromZ(z, activationName) {
  if (activationName === "relu") {
    return z > 0 ? 1 : 0;
  }
  if (activationName === "tanh") {
    const t = Math.tanh(z);
    return 1 - t * t;
  }
  if (activationName === "linear") {
    return 1;
  }
  if (activationName === "softmax") {
    return 1;
  }
  return sigmoidPrime(z);
}

function softmax(values) {
  if (!Array.isArray(values) || values.length === 0) {
    return [];
  }
  let max = values[0];
  for (let i = 1; i < values.length; i += 1) {
    if (values[i] > max) {
      max = values[i];
    }
  }
  const exps = values.map((value) => Math.exp(value - max));
  const sum = exps.reduce((acc, value) => acc + value, 0);
  if (!Number.isFinite(sum) || sum <= 0) {
    return values.map(() => 0);
  }
  return exps.map((value) => value / sum);
}

function sigmoid(x) {
  return 1 / (1 + Math.exp(-x));
}

function sigmoidPrime(x) {
  const s = sigmoid(x);
  return s * (1 - s);
}

function spacedY(count, height) {
  const top = 108;
  const bottom = height - 84;
  if (count === 1) {
    return [(top + bottom) / 2];
  }
  const step = (bottom - top) / (count - 1);
  return Array.from({ length: count }, (_, idx) => top + step * idx);
}

function svgText(content, x, y, className, anchor) {
  const textNode = document.createElementNS("http://www.w3.org/2000/svg", "text");
  textNode.textContent = content;
  textNode.setAttribute("x", String(x));
  textNode.setAttribute("y", String(y));
  textNode.setAttribute("class", className);
  textNode.setAttribute("text-anchor", anchor);
  return textNode;
}

function aFormat(n) {
  return Number(n).toFixed(3);
}

function wFormat(n) {
  return Number(n).toFixed(2);
}

function cloneDeep(obj) {
  return JSON.parse(JSON.stringify(obj));
}

function clampInt(value, min, max, fallback = min) {
  const parsed = Number.parseInt(String(value), 10);
  if (!Number.isFinite(parsed)) {
    return fallback;
  }
  return Math.min(max, Math.max(min, parsed));
}

function normalizeDataAmount(value) {
  if (value === "max") {
    return "max";
  }
  const numeric = Number.parseInt(String(value), 10);
  if (!Number.isFinite(numeric)) {
    return DEFAULT_DATA_AMOUNT;
  }
  const match = DATA_AMOUNT_OPTIONS.find((option) => option !== "max" && option === numeric);
  return match ?? DEFAULT_DATA_AMOUNT;
}

function normalizeTestSplitPct(value) {
  const numeric = Number.parseInt(String(value), 10);
  if (!Number.isFinite(numeric)) {
    return DEFAULT_TEST_SPLIT_PCT;
  }
  const match = TEST_SPLIT_OPTIONS.find((option) => option === numeric);
  return match ?? DEFAULT_TEST_SPLIT_PCT;
}

function arrayShallowEqual(a, b) {
  if (a.length !== b.length) {
    return false;
  }
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) {
      return false;
    }
  }
  return true;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}
