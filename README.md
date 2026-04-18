# Neural Network Studio

![Neural Network Studio main preview](./assets/readme-main.png)

Interactive, browser-based neural network visualizer for training and inference experiments across multiple datasets.

## Live Demo

- Deployed app: https://tybreen.github.io/Neural-Network-Studio/

## Project Background

This was a **"vibe code only"** project for my Intro to AI college class.

I used **GPT-5.3 Codex** to build the project end-to-end. The assignment requirement was to fully vibe-code a project and present it **without manually touching any code**.

## What This Project Does

- Visualizes a feed-forward neural network in real time.
- Supports multiple training modes:
  - Full-batch training
  - Single-sample training
  - Layer-by-layer training steps
- Supports multiple inference modes:
  - Full inference pass
  - Single-sample inference
  - Layer-by-layer inference steps
- Tracks training and inference progress with step indicators.
- Displays core metrics:
  - Accuracy and loss chart
  - Accuracy, precision, recall, and F1 (for classification)
  - Confusion matrix (for classification)
- Allows architecture and behavior tuning:
  - Hidden layer count and layer sizes
  - Hidden/output activations
  - Weight sliders for inspection and manual adjustments

## Datasets Included

- Loan Approval (binary classification)
  - `data/loan/train.csv`
  - `data/loan/test.csv`
- Iris Flowers (multiclass classification)
  - `data/iris/iris.csv`
- Ames Housing Prices (regression)
  - `data/housing/ames_train.csv`

The app normalizes data by dataset and adjusts behavior for classification vs. regression tasks.

## Tech Stack

- `index.html`
- `styles.css`
- `app.js` (vanilla JavaScript)
- Local CSV dataset files

No build step is required.

## Running Locally

Because datasets are loaded with `fetch`, run this with a local HTTP server (do not open with `file://`).

### Option A: Node `serve`

```bash
npx serve .
```

Then open the local URL shown in your terminal.

### Option B: VS Code Live Server

Open the project in VS Code and run the **Live Server** extension on `index.html`.

## How To Use

1. Open the app.
2. (Optional) Enable `Advanced` controls.
3. Choose a dataset and speed.
4. Train using:
   - `Train Network`
   - `Train One Sample`
   - `Train by Layer Step`
5. Run inference using:
   - `Run Inference`
   - `Run One Inference Sample`
   - `Run Inference Layer Step`
6. Toggle optional panels (`Accuracy/Loss`, `Weight Sliders`, `Architecture`) to inspect model internals.
7. Use `Randomize` to reset weights and `Stop` to interrupt active runs.

## Repository Structure

```text
.
├── README.md
├── Main_Readme_Image.png
├── assets/
│   └── readme-main.png
├── index.html
├── styles.css
├── app.js
├── favicon.svg
└── data/
    ├── housing/ames_train.csv
    ├── iris/iris.csv
    └── loan/
        ├── train.csv
        └── test.csv
```

## Notes

- This project is built for learning, visualization, and intuition.
- It is not intended to be a production machine-learning framework.
