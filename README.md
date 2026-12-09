# Indian number plate detection and recognition

The detector is a YOLOv8n model fine-tuned for three epochs on CCPD vehicle photos. Full-photo inference runs the same detector on the original image and two color-inverted views. The plate reader always receives original-color pixels. The Gradio app and the CLI read each crop with three trained models. The Indian CRNN handles familiar plate styles, the FastPlateOCR compact convolutional transformer (CCT) reads the plate as a whole, and the English PP-OCRv5 recognizer reads text lines. For taller crops the reader also tries the upper and lower rows in reading order. A small logistic model selects among their transcriptions using visual confidence, agreement and common Indian plate formats. An unusual format can still win.

## Run locally

Use Python 3.12 and run these commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python gradio_app.py
```

Use **Vehicle photo** to run detection followed by OCR. Use **Plate crop** for an image from `all_plates/` or another already-cropped plate. The app uses the bundled `models/yolov8_3e.pt` detector and the Indian reader in `models/best_plate_ocr_model.pth`. On first use it can fetch the Indian CRNN from its model repository and download two checksum-verified ONNX models into `models/plate-ocr/`. Recognition then runs locally. [Indian CRNN](https://huggingface.co/zenitsu09/indian-plate-ocr-model) · [FastPlateOCR CCT-S v2](https://github.com/ankandrew/fast-plate-ocr) · [PP-OCRv5 English model](https://huggingface.co/PaddlePaddle/en_PP-OCRv5_mobile_rec) · [ONNX export](https://huggingface.co/monkt/paddleocr-onnx)

The photo and crop tabs each include three Indian examples. The original photos and matching crops come from WitVix’s Indian Truck License Plates (LPD+LPR) Sample v3, distributed under CC BY-NC 4.0. The filenames in `images/indian/` match the source archive. [Dataset](https://www.kaggle.com/datasets/witvixsystem/indian-truck-license-plates-sample) · [License](https://creativecommons.org/licenses/by-nc/4.0/)

In **Video tracking**, select **Load road example**, upload a video, or use the camera icon to record a clip. For a recording, allow camera access and stop recording before selecting **Track plates**. The app processes each frame and returns a playable annotated MP4, a table of voted readings by track ID, and a downloadable CSV. Camera capture works on localhost or HTTPS, and the app requests video only.

The road example loads from its pinned source when first selected. For an offline demo, save the source MP4 to `results/demo/road.mp4` before launch. [Daylight road clip](https://github.com/vipulcj/AUTOMATIC-LICENSE-PLATE-RECOGNITION-FOR-INDIAN-VEHICLES-/blob/1ec0e751a3d3ce1e4b81f3d809e7c97089c7b834/input.mp4)

The CLI takes a full vehicle photo and writes the annotated result under `results/`.

```bash
python -m scripts.number_plate_recognition_pipeline path/to/vehicle.jpg
python -m scripts.number_plate_recognition_pipeline images/image1.jpg --ocr ccpd
```

The second command reproduces the older Chinese-plate workflow using its bundled CRNN. The Chinese demo images and historical `ccpd_evaluation_results.json` belong to that workflow. The historical file lists 2,000 inputs and 1,922 detailed outcomes.

## Data and training

- The detector training notebook loads the [CCPD detection dataset](https://huggingface.co/datasets/zenitsu09/ccpd-yolo-detection) and fine-tunes YOLOv8n. See [detector training](notebook/train_yolov8_model.ipynb).
- The original [Indian OCR notebook](notebook/train_ocr_model.ipynb) uses the [1,709-row Indian crop dataset](https://huggingface.co/datasets/zenitsu09/indian-number-plate). It splits by image row. Several rows show the same registration, so its validation score can include identities also seen in training. The local CSV pairs `merged_filename` with `plate_text`. Its coordinates refer to the original vehicle photos.
- The external data used for the local fine-tune are **WitVix, Indian Truck License Plates (LPD+LPR) Sample, v3**. The archive contains 470 full vehicle photos, 589 labeled crops, COCO annotations, and the publisher's README. It is licensed CC BY-NC 4.0. WitVix reports human verification for 341 of the 589 transcriptions. The sample primarily covers commercial vehicles. [Dataset and terms](https://www.kaggle.com/datasets/witvixsystem/indian-truck-license-plates-sample)
- A second [Kaggle OCR collection](https://www.kaggle.com/datasets/kp00011/indian-vehical-number-plate-ocr-labeled-dataset) overlaps the original Indian corpus on 1,669 of its 1,690 registration labels counted by row. It is excluded from training and evaluation here.

### Reproduce the Indian OCR experiment

Download and unpack v3 of the WitVix sample. Pass the directory containing `plates.csv`, `plates/`, and `images/`. Provide the original local CSV and its corresponding crop directory separately. Start with the published Indian checkpoint at `models/best_plate_ocr_model.pth`.

```bash
python -m scripts.indian_ocr_experiment \
  --local-csv /path/to/ccpd/all_plates.csv \
  --local-images /path/to/ccpd/all_plates \
  --witvix-dir /path/to/witvix-v3 \
  --output results/indian-run --epochs 6
```

A seeded split assigns external vehicle identities to training, validation, or test after excluding identities in the original corpus. Each epoch combines external training crops with an equal-sized sample of distinct original plate identities when available. The original 1,709-crop score is a training-corpus diagnostic. The external test identities are reserved until validation selects the checkpoint. This local comparison describes the WitVix sample only.

The run writes `split.csv`, `metrics.json`, and a separate `candidate.pth` if validation improves. Model selection uses whole-plate exact match, with character error rate (CER, edit distance divided by reference characters) as a tiebreaker. An evaluation-only run uses `--epochs 0`. The Gradio app and the Indian CLI accept an explicit checkpoint override.

```bash
PLATE_OCR_CHECKPOINT=results/indian-run/candidate.pth python gradio_app.py
python -m scripts.number_plate_recognition_pipeline path/to/vehicle.jpg \
  --checkpoint results/indian-run/candidate.pth
```

To reproduce the original single-pass detector results, evaluate full photos using the same external test identities. Each detected box can match at most one reference box at intersection-over-union of at least 0.5. The confidence cutoff is 0.5, as in the app.

```bash
python -m scripts.evaluate_indian_pipeline --witvix-dir /path/to/witvix-v3 \
  --split results/indian-run/split.csv --checkpoint results/indian-run/candidate.pth \
  --output results/indian-run/pipeline.json
```

### Local six-epoch result

The external split contained 330 training, 70 validation, and 70 test vehicle identities. The six-epoch checkpoint scored highest on validation under the rule above. Each entry below counts an exact match only when every character agrees with the supplied label.

| Measure | Published Indian CRNN | Fine-tuned CRNN |
| --- | ---: | ---: |
| Exact readings on the original 1,709 crops (training corpus diagnostic) | 1,634 | 1,644 |
| Exact readings on 85 held-out truck crops | 1 | 1 |
| Character error rate on those 85 crops | 71.45% | 57.96% |
| Plates both detected and read exactly in the 70 held-out photos | 0/85 | 1/85 |

The same CCPD detector matched 16 of 85 annotated boxes at the stated thresholds. Fine-tuning reduced character errors, but complete readings on the truck crops remained rare. The published CRNN is available separately through `--ocr crnn`.

## OCR architecture comparison

The CRNN resizes every crop to 160 × 32 and emits a single sequence along the width of the image. The original training crops had a median width-to-height ratio of 3.64. The external validation crops had a median ratio of 1.61, and 61 of 88 had two text rows. On those same 61 crops the English PP-OCRv5 reader went from zero exact readings on the whole crop to 39 when the rows were placed side by side. The combined reader infers layout from crop geometry and image content.

We fit the 12-parameter transcription selector on the 416 external training crops plus 160 original crops selected with seed 42. We compared preprocessing on the 88 validation crops and froze the reader before evaluating it on the same 85 test crops used in the earlier experiment. The deployed reader accepts only crop pixels. The report uses layout annotations to summarize errors. The reported test set is a local comparison on commercial vehicles, and some reference labels were machine-generated.

| Reader on 85 held-out WitVix crops | Whole plates correct | Character error rate |
| --- | ---: | ---: |
| Published Indian CRNN | 1/85 | 71.45% |
| Locally fine-tuned CRNN | 1/85 | 57.96% |
| FastPlateOCR CCT-S v2, whole crop | 32/85 | 14.82% |
| English PP-OCRv5, whole crop | 17/85 | 56.26% |
| Combined reader with row preprocessing | 72/85 | 4.13% |

The combined reader matched 51 of 57 two-line labels and 21 of 28 single-line labels. It also matched 1,653 of the 1,709 original crop labels. In the original single-pass run on the 70 held-out full photos, the CCPD detector matched 16 of 85 reference boxes at the original thresholds. The combined reader read 13 of those 16 correctly, giving 13/85 end-to-end.

To evaluate the packaged reader, use the original crop CSV, WitVix v3 and the saved split from the six-epoch experiment.

```bash
python -m scripts.compare_plate_readers \
  --local-csv /path/to/ccpd/all_plates.csv --local-images /path/to/ccpd/all_plates \
  --witvix-dir /path/to/witvix-v3 --split results/indian-run/split.csv \
  --report results/indian-run/reader-comparison.json
python -m scripts.evaluate_indian_pipeline --reader combined \
  --witvix-dir /path/to/witvix-v3 --split results/indian-run/split.csv \
  --output results/indian-run/combined-pipeline.json
```

The crop report includes exact matches and character error rate by layout. Use `--fit-weights path/to/weights.json` in place of `--report` to reproduce the fitted selector. The external training and test sets are disjoint by registration. The original crop collection is a training-corpus diagnostic.

## Improving full-photo detection with fixed weights

The Indian demo uses `models/yolov8_3e.pt` for all three passes. The first pass uses the original at 640 pixels. The second uses the color negative at 640. The third reduces the frame height by a factor of 1.4 and runs on the negative at 800. Predicted coordinates are mapped back to the original frame. Overlapping boxes are suppressed at IoU 0.45 and coordinates are averaged across neighbors with IoU of at least 0.55, weighted by YOLO confidence.

The original view proposes boxes at confidence 0.10, and the inverted views at 0.015. A box passes on visual evidence at confidence 0.70, or when two views each score at least 0.35. A weaker box can pass when the pre-existing OCR reads a common registration format or two reader families agree, and a supporting transformer or text-line read scores at least 0.88. These scores are model outputs. For OCR, crops receive 5% padding per side and come from the original photo. The CCPD recognition mode and explicit standalone CRNN checkpoints still use the original detector settings.

### Paired test on the WitVix truck photos

Settings were chosen on 70 validation photos with 88 reference plates. On validation, a single original-color pass found 14/88 and a color-negative pass found 48/88 at the same resolution and 0.50 confidence. The inverted grayscale pass found 13/88. This points to sensitivity to color. In a simple HSV check, 90/100 sampled CCPD crops had a blue region and 81/88 Indian validation crops had a yellow region, using the same minimum area of 22% for both colors.

We then froze the settings and used the same 70 test photos, 85 annotated plates and combined OCR reader as the earlier comparison. A correct localization requires one-to-one matching at IoU of at least 0.50. An end-to-end match also requires the entire registration string to equal the reference.

| Test measure | Original pass | New pipeline |
| --- | ---: | ---: |
| Matched plates | 16/85 | 72/85 |
| Detection precision | 16/23 (69.6%) | 72/83 (86.7%) |
| Unmatched predictions | 7 | 11 |
| Exact end-to-end reads | 13/85 (15.3%) | 60/85 (70.6%) |
| Median detection plus OCR time on the local CPU | 20 ms | 250 ms |

Visual evidence alone matched 58/85 plates in the new pipeline. OCR verification raised that total to 72. Two-line matches went from 4/57 to 49/57. Of the 69 baseline misses, 30 had a box at IoU 0.50 below the score cutoff, 8 had only partial overlaps, and 31 had no box reaching IoU 0.10 when rescanned at confidence 0.01. The latency measurement covers inference and verification on all proposed boxes and excludes file I/O. The data are mainly commercial trucks, and WitVix reports that some reference transcriptions were machine-generated.

Run the paired comparison locally:

```bash
python -m scripts.evaluate_indian_pipeline --reader combined --detector compare \
  --partition test --witvix-dir /path/to/witvix-v3 --split results/indian-run/split.csv \
  --output results/indian-run/detection-test.json
```

Use `--partition validation --audit-views` to reproduce the controlled color, scale and threshold checks. The image CLI defaults to the new pipeline for Indian plates. Pass `--detector baseline` to reproduce single-pass behavior.

## Video tracking

Run the tracker from the repository root on a constant-frame-rate video. It uses the same CCPD detector and Indian OCR ensemble as the image pipeline.

```bash
python -m scripts.track_plates traffic.mp4 --output results/traffic
```

The output directory contains a silent annotated MP4, one row per tracker ID in `tracks.csv`, per-frame boxes and readings in `observations.csv`, and measured throughput in `run.json`. Frame numbers start at zero. The `confidence` column records the raw detector score. Use a fresh output directory for each run.

ByteTrack associates plate boxes by motion and overlap. A visually accepted or OCR-confirmed detection can start a new ID. An unconfirmed detection above ByteTrack’s low threshold can maintain an active track through its second association pass. Only accepted readings vote. The most frequent full string wins, with the earliest observation breaking a tie. The one-frame baseline uses the first nonempty reading for the same predicted ID. Processing every frame is the default. With `--stride 5`, the tracker processes every fifth frame and the output MP4 uses one fifth of the source frame rate.

The [video pilot](evaluation/video/README.md) includes source clips, manual keyframe labels and evaluation commands. The six-epoch Indian CRNN candidate and fitted reader selector are available in the [Hugging Face experiment](https://huggingface.co/zenitsu09/indian-plate-ocr-model/tree/5af8c3073f2fb0864afd967e1dfd78c00e50a7fd/experiments/witvix-v3). The deployed reader uses the original Indian CRNN within the ensemble.
