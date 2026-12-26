# Ultrasound Image Analysis — Multi-Task Machine Vision

This is a code-only copy of the collaborative DSAI5206 Group 4 ultrasound multi-task project. The original team developed the system for classification, segmentation, detection and regression. The project starts from a shared ResNet-18 baseline and moves to **four independently trained models** (one per task type) because the joint model suffered from conflicting gradients across tasks. A single joint inference script combines the four models into one submission file, and a compression step guarantees the file stays below the 1MB submission limit.

---

## Project overview

This project processes 8,500 ultrasound images across four image-analysis tasks. The final system uses task-specific neural networks and an ensemble routing approach for segmentation.

**My contribution:** segmentation-method review, analysis of the six-model ensemble and per-task results, and preparation of the project presentation and technical explanation.

**Repository scope:** the source provided by the original collaborative project is retained here, including the original instructor-provided baseline. Datasets, medical images, model checkpoints, submission outputs and externally hosted artifacts are **not included**. The scores below are the team's reported experimental results; this code-only copy has not been independently rerun. Access and redistribution are subject to the original contributors' and data providers' permissions.

---

## 1. Final results

| Task           | Metric (direction) | Group 4 score | Leaderboard rank |
| -------------- | ------------------ | ------------- | ---------------- |
| Classification | Macro F1 (higher)  | 66.19         | 11               |
| Segmentation   | DSC (higher)       | 86.41         | 10               |
| Detection      | mAP50:95 (higher)  | 39.59         | 13               |
| Regression     | MAE (lower)        | 5.14          | 10               |

The detection and regression scores exceed the Strong benchmark, while the classification and segmentation scores sit in the Moderate-to-Strong range.

---

## 2. Repository structure

```
machine_vision_project/
├── src/                     # All Python source files (flat layout)
│   ├── test_inference.py    # Joint inference that builds the submission JSON
│   ├── compress_json.py     # Rounds floats and compresses a JSON below 1 MB
│   ├── dataset.py           # NPZ datasets, samplers and collation
│   ├── model_factory.py     # Instructor baseline ResNet-18 factory (restored)
│   ├── utils.py             # Losses, seeding, metrics and reporting helpers
│   ├── train_*.py           # Per-task training scripts (see Section 6)
│   ├── verify_*.py          # Validation, TTA and ensemble verification
│   └── plot_*.py            # Figure generation scripts (see Section 7)
├── checkpoints/             # Trained model weights and validation CSVs
│   ├── classification/      # Six ConvNeXt-Tiny checkpoints
│   ├── segmentation/        # Six routed models plus an archived data-centric model
│   ├── detection/           # Production ResNet-50 P2 CenterNet (EMA) plus an archived model
│   └── regression/          # Three ResNet-50 heatmap models
├── configs/
│   └── seg_route.json               # Routing for the six-model segmentation ensemble
├── data/
│   ├── train.npz            # 5,000 labelled images
│   ├── val.npz              # 500 labelled images
│   └── test.npz             # 3,000 images for inference
├── outputs/                 # Verification tables and generated figures
├── requirements.txt
└── README.md
```

All images are stored as `256 × 256 × 3` uint8 arrays. Regression coordinates are normalized to `[0, 1]`, and the reported MAE is scaled back to the pixel grid. The segmentation masks are converted to polygon contours in the output.

---

## 3. Environment setup

The project was developed on Linux with Python 3.12, CUDA 12.2 and an NVIDIA A6000 GPU. A GPU is required for reasonable training time; inference also runson CPU but is much slower.

Create and activate a conda environment, then install the dependencies.

```bash
conda create -n [your_enviornment_name] python=3.12 -y
conda activate [your_enviornment_name]
pip install -r requirements.txt
```

The `requirements.txt` installs PyTorch from the CUDA 11.8 wheel index. The bundled CUDA 11.8 runtime is backward-compatible with the CUDA 12.2 driver onthe development machine, so no separate CUDA toolkit installation is needed.If PyTorch is already installed in your environment, you can skip it and install only the remaining packages.

---

## 4. Running joint inference

Run the command from the project root. The script automatically adds the `src` directory to the Python path, and all data and checkpoint paths are resolvedrelative to the current directory, so no manual `PYTHONPATH` setup is needed. Default arguments refer to the expected checkpoint paths. Obtain authorized model checkpoints and dataset files separately before running inference.

```bash
python src/test_inference.py --uuid <YOUR_UUID>
```

A single run produces the complete four-task submission under `outputs/`. Run `compress_json.py` afterwards to shrink it below the 1 MiB upload limit. In the original experimental workspace, each checkpoint folder contained a model weight and validation report CSV. The checkpoints used by each task are described below.

- **Classification(`checkpoints/classification/`)**
  All classification models are ConvNeXt-Tiny. There are six folders, but onlyfive checkpoints are loaded by default; they differ in the pooling head, inputresolution and random seed.
  
  | Folder                           | Source and meaning                                                                                                                          | Val. Macro F1   | Loaded by default |
  | -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- | --------------- | ----------------- |
  | external                         | Standalone production model with a GAP head; the first checkpoint and the sole model for the override tasks                                 | 0.6928          | Yes (first)       |
  | convnext_classification_only_tta | Backup of the same training run as external; per-image probabilities were verified as identical, so it is archived rather than loaded twice | 0.6928          | No (duplicate)    |
  | convnext_cls_gapgmp256_s42 / s43 | GAP+GMP dual-pooling head at 256 resolution, two random seeds                                                                               | 0.6411 / 0.6811 | Yes               |
  | convnext_cls_gap320_s42 / s43    | GAP head at 320 resolution, two random seeds                                                                                                | 0.6719 / 0.6801 | Yes               |
  
  For CLS_03 and CLS_05, the two tasks with the strongest domain shift, onlythe first production model (external) is used. The other seven tasks averageall five loaded checkpoints equally. Every model applies native four-view TTA:the main view resized to its own training resolution, the horizontal flip ofthat view, and two fixed native-scale views at 224 and 288. The native viewsare not resized to the model's training size, which adds scale diversity. Thefour softmax outputs are averaged within each model and then averaged acrossthe active models.

- **Segmentation(`checkpoints/segmentation/`, defined by `configs/seg_route.json`)**
  There are six segmentation models with different backbones and resolutions,and every model uses horizontal-flip TTA.
  
  | Model folder                  | Backbone        | Resolution |
  | ----------------------------- | --------------- | ---------- |
  | resnet50_segment_only_augment | ResNet-50       | 256        |
  | resnet50_seg_weightedce       | ResNet-50       | 256        |
  | resnet50_seg_geo_f0           | ResNet-50       | 256        |
  | seg_geo_effb4                 | EfficientNet-B4 | 256        |
  | seg_geo_effb4_320             | EfficientNet-B4 | 320        |
  | seg_geo_r50_320               | ResNet-50       | 320        |
  
  The route is selected per task under the official metric (global foregroundDice, sum-based). SEG_04 uses seg_geo_effb4_320 alone, because that taskregresses when all models are ensembled and the single model is more stablethere. The other eleven tasks use the six-model probability ensemble.

- **Detection(`checkpoints/detection/`)**
  
  | Folder                     | Source and meaning                                                                                                                                                                                                                               | Loaded by default |
  | -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------- |
  | resnet50_det_centernet_p2  | Production model trained by the teammate: ResNet-50 with the P2/stride-4 feature level, 300 epochs, EMA (decay 0.999), head dropout 0.3 and CIoU. DET_01 uses the GAP head while DET_02/03 use CenterNet spatial heatmap heads; test score 39.59 | Yes               |
  | resnet50_det_centernet_s42 | Our own single-seed P3 control model, kept as an archive and excluded from the default run                                                                                                                                                       | No                |
  
  Only the production model is loaded by default. It predicts on the originalimage and the horizontal flip, and the normalized boxes and objectness scoresare averaged equally.

- **Regression(`checkpoints/regression/`)**
  
  The three folders are all ResNet-50 Gaussian heatmap models that differ onlyin random seed, and all three are loaded by default:reg_heatmap_v2_r50_s42, reg_v2_s123 and reg_v2_s2026. Inference usestask-aware flipping, where REG_03 is never flipped because its landmarks areleft-right symmetric. The three heatmaps are averaged first, and a singlesoft-argmax is then applied to the averaged heatmap to recover the 0–1normalized coordinates, rather than converting each model to coordinatesbefore averaging.
  
  

---

## 5. Compressing the submission

The submission must be a UTF-8 JSON file smaller than 1MB. After inference, run the compression script. It rounds floats to six decimals,
removes whitespace and, when still too large, simplifies segmentation polygons.

```bash
python src/compress_json.py outputs/final_submission.json
```

This writes `outputs/final_submission_compressed.json` next to the original. Always upload the compressed file and confirm its size before submitting.

---

## 6. Reproducing model training

Each task is trained independently. The commands below use the default hyperparameters that produced the shipped checkpoints; override flags such as`--seed` or `--output-dir` as needed.

```bash
# Classification: ConvNeXt-Tiny with balanced sampling and augmentation
python src/train_classification_balanced.py --dataset-root data \
  --output-dir outputs/convnext_classification --seed 42

# Segmentation: train the routed ResNet-50 / EfficientNet-B4 variants;
# verify_seg_ensemble.py then assembles configs/seg_route.json from them
python src/train_segment.py --dataset-root data \
  --output-dir outputs/resnet50_segment_only_augment --seed 42

# Detection: ResNet-50 P2 CenterNet (GAP head for DET_01, spatial heads for
# DET_02/03). The shipped checkpoint was produced by the teammate's 300-epoch
# run with EMA (decay 0.999), the P2/stride-4 layer, head dropout 0.3 and CIoU
# loss; copy-paste was disabled. The local script builds the same architecture
# and accepts the same P2 option.
python src/train_detection_centernet.py --dataset-root data \
  --output-dir outputs/resnet50_det_centernet --use-p2 --head-dropout 0.3 --seed 42

# Regression: ResNet-50 FPN heatmap with soft-argmax
python src/train_regression_heatmap.py --dataset-root data \
  --output-dir outputs/reg_heatmap --encoder resnet50 --seed 42
```

The supporting scripts `train_classification_v2.py`, `train_detection_fpn.py`,`train_seg_datacentric.py`, `train_regression.py` and `train_cls_harmonized.py`provide alternative architectures, the earlier FPN detection model, the data-centric segmentation model and the domain-adaptation experiment. The original `train.py` is the instructor's joint baseline and is kept for reference only.

---

## 7. Verification and figure scripts

The `verify_*` scripts evaluate models on the validation set, run TTA and ensemble checks, and export CSV/JSON summaries plus paired bootstrap results.

| Script                                                       | Purpose                                                  |
| ------------------------------------------------------------ | -------------------------------------------------------- |
| verify_seg_ensemble.py                                       | Per-task segmentation routing and model selection        |
| verify_cls_unified_tta.py                                    | Unified multi-view TTA across classification checkpoints |
| verify_cls_fusion.py / verify_cls_candidates2.py             | Probability fusion and candidate comparisons             |
| verify_cls_dedup_ensemble.py / verify_cls_diagnose_family.py | De-duplication and error taxonomy                        |
| verify_harmonized_candidate.py                               | Domain-adversarial (DANN) candidate evaluation           |
| verify_det_tta.py                                            | Detection TTA and multi-seed box ensembles               |
| verify_reg_tta.py / verify_reg_heatmap_ensemble.py           | Regression TTA and heatmap ensembles                     |

The figure and diagnostic scripts produce the presentation visuals.

| Script                   | Output                                             |
| ------------------------ | -------------------------------------------------- |
| plot_score_benchmark.py  | Score bars against the Naive/Moderate/Strong lines |
| plot_det_maps.py         | Per-task detection mAP grouped bars                |
| plot_det_box_overlay.py  | Ground-truth vs predicted box overlays             |
| analysis_cls_features.py | t-SNE feature embeddings                           |
| inspect_cls_errors.py    | Classification error sample grids                  |
| inspect_reg_errors.py    | Landmark regression error overlays                 |
| visualize_seg_error.py   | Segmentation boundary error analysis               |
