# TrajectoryConsistencyLoss

Unsupervised fine-tuning of cell segmentation models using trajectory-based temporal consistency.

## Overview

This repository provides an implementation of a trajectory-based temporal consistency framework for unsupervised fine-tuning of cell segmentation models in time-lapse microscopy images.

The proposed approach exploits prior knowledge of cell motion to identify and correct temporally inconsistent segmentation predictions without requiring manual annotations of the fine-tuning sequences.

The framework relies on:

- Differentiable centroid extraction from probability maps or spatial flow fields.
- Kalman filter-based association of cell observations into trajectories.
- Trajectory likelihood evaluation under Brownian or directed motion models.
- Unsupervised fine-tuning through a trajectory-based temporal consistency loss.

![Overview of the proposed framework](figures/method_overview.png)

## Repository structure

```text
TrajectoryConsistencyLoss/
├── config.py
├── src/                  # Core implementation
├── scripts/              # Preprocessing, fine-tuning, inference and evaluation
├── comparison_methods/   # Overlap-based temporal consistency baseline
├── figures/              # Figure generation
└── external/             # External dependencies
```

## Installation

Clone the repository and navigate to its root directory.

The implementation relies on Python 3.10, PyTorch, PyTorch Lightning and Cellpose.

Detailed dependency versions and installation instructions will be provided in the environment configuration file.

All commands below should be executed from the root of the repository.


## Configuration

Before running the experiments, configure the paths in config.py:

DATA_DIR: root directory containing the datasets.

DATASETS: paths to the individual datasets and sequences.

RESULTS_DIR: root directory where training outputs, predictions, evaluation metrics and generated figures are saved.

## Datasets

The method is evaluated on three publicly available datasets from the [Cell Tracking Challenge](https://celltrackingchallenge.net/).

| Dataset | Motion model | Pretrained model | Centroid extractor |
|---|---|---|---|
| Fluo-N2DH-GOWT1 | Brownian | nuclei | Probability-based |
| Fluo-N2DL-HeLa | Brownian | nuclei | Probability-based |
| PhC-C2DH-U373 | Directed | cyto3 | Flow-based |

For each dataset, sequence 01 is used to estimate the motion model parameters, while sequence 02 is used for unsupervised fine-tuning and evaluation.

Dataset paths and preprocessing parameters are defined in `config.py`.

## Data preprocessing

Images are normalized using the 1st and 99th intensity percentiles, rescaled according to the average cell diameter, and centrally cropped or padded to 512 × 512 pixels.

Average cell diameters are estimated from reference segmentations of the first frame of sequence 01 and stored in `config.py`.

```bash
python -m scripts.preprocess --dataset GOWT1 --seq 01 02 --pretrained nuclei

python -m scripts.preprocess --dataset Hela --seq 01 02 --pretrained nuclei

python -m scripts.preprocess --dataset PHC --seq 01 02 --pretrained cyto3
```

## Unsupervised fine-tuning

Motion model covariance matrices Q and R are estimated directly within the fine-tuning pipeline.

### Fluo-N2DH-GOWT1

```bash
python -m scripts.finetune \
    --dataset GOWT1 \
    --seq 02 \
    --pretrained nuclei \
    --kalman-model brownian \
    --prob-loss \
    --lr 1e-5
```

### Fluo-N2DL-HeLa

```bash
python -m scripts.finetune \
    --dataset Hela \
    --seq 02 \
    --pretrained nuclei \
    --kalman-model brownian \
    --prob-loss \
    --lr 1e-5
```

### PhC-C2DH-U373

```bash
python -m scripts.finetune \
    --dataset PHC \
    --seq 02 \
    --pretrained cyto3 \
    --kalman-model directed \
    --flow-loss \
    --lr 1e-5
```

### Fine-tuning parameters

The available arguments can be displayed using:

```bash
python -m scripts.finetune --help
```

The probability-based and flow-based centroid extractors can be enabled using `--prob-loss` and `--flow-loss`, respectively.

## Comparison method

The implementation of the overlap-based temporal consistency baseline is provided in `comparison_methods/`.

This baseline constrains the consistency of segmentation predictions between consecutive frames.

## Inference

Segmentation predictions can be generated using pretrained or fine-tuned Cellpose models.

### Pretrained model

```bash
python -m scripts.predict \
    --dataset GOWT1 \
    --seq 02 \
    --mode cellpose \
    --model-type nuclei
```

### Fine-tuned model

```bash
python -m scripts.predict \
    --dataset GOWT1 \
    --seq 02 \
    --mode cellpose_finetune \
    --model-type nuclei \
    --run-id <RUN_ID>
```

Replace `<RUN_ID>` with the identifier of the corresponding training run.

The inference script saves instance segmentation masks, spatial flow fields and cell probability maps.

## Evaluation

Segmentation performance is evaluated using:

- Per-cell intersection over union (IoU).
- Detection F1-score at different IoU thresholds.

```bash
python -m scripts.evaluate \
    --dataset GOWT1 \
    --seq 02 \
    --mode cellpose_finetune \
    --model-type nuclei \
    --run-id <RUN_ID>
```

Global metrics and individual cell IoU values are saved in the corresponding prediction directory.

## Reproducing the quantitative results

The quantitative figure compares the pretrained Cellpose model, overlap-based temporal consistency fine-tuning and the proposed trajectory-based temporal consistency fine-tuning.

Cells are divided into three categories according to their initial segmentation quality:

- All cells.
- Poorly segmented cells (pretrained IoU < 0.5).
- Well-segmented cells (pretrained IoU ≥ 0.5).

After generating and evaluating the segmentation predictions, specify the corresponding run identifiers in `figures/quantitative_results.py`.

Generate the quantitative figure using:

```bash
python -m figures.quantitative_results
```

## Citation

Citation information will be added upon publication.

## License

License information will be provided before the public release.