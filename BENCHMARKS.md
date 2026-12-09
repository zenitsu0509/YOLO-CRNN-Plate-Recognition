# Benchmarks and results

The evaluation measures three different tasks. Crop OCR starts from a supplied plate box. Full-photo evaluation requires the system to find the box before it can earn credit for a reading. Video evaluation checks whether the same vehicle keeps its ID and whether its final registration is correct. [Aggregate results in JSON](evaluation/results.json) · [Pipeline architecture](ARCHITECTURE.md)

## Test data

The WitVix v3 sample contains 470 Indian commercial vehicle photos and 589 labeled plate crops. A photo can show the same registration in several places. We excluded registrations present in the original Indian corpus, shuffled the remaining identities with seed 42, and kept all crops of an identity in one partition. [Dataset and license](https://www.kaggle.com/datasets/witvixsystem/indian-truck-license-plates-sample) · [Split implementation](scripts/indian_ocr_experiment.py)

| WitVix partition | Registration identities | Plate crops |
| --- | ---: | ---: |
| Training | 330 | 416 |
| Validation | 70 | 88 |
| Test | 70 | 85 |

WitVix reports that 341 of the 589 transcriptions were human-verified. The original Indian corpus has 1,709 crops and includes repeated registrations. Scores on those crops are training-corpus diagnostics. A second Kaggle collection shared registration labels with the original corpus on 1,669 of its 1,690 rows and was excluded. The test set was reused to compare successive versions. Its results describe this truck sample. [Original Indian crops](https://huggingface.co/datasets/zenitsu09/indian-number-plate) · [Overlapping collection](https://www.kaggle.com/datasets/kp00011/indian-vehical-number-plate-ocr-labeled-dataset)

## OCR on supplied crops

**Exact match** requires every character in the supplied registration to match. **Character error rate (CER)** is the sum of character insertions, deletions and substitutions divided by the total number of reference characters. All five rows use the same 85 test crops and 823 reference characters. [Scoring implementation](scripts/ocr_metrics.py) · [Archived crop reports](https://huggingface.co/zenitsu09/indian-plate-ocr-model/tree/5af8c3073f2fb0864afd967e1dfd78c00e50a7fd/experiments/witvix-v3)

| Reader | Exact registrations | Character edits | CER |
| --- | ---: | ---: | ---: |
| Published Indian CRNN | 1/85 | 588 | 71.45% |
| Six-epoch Indian CRNN candidate | 1/85 | 477 | 57.96% |
| FastPlateOCR CCT-S v2, whole crop | 32/85 | 122 | 14.82% |
| English PP-OCRv5 mobile, whole crop | 17/85 | 463 | 56.26% |
| Default ensemble with row preprocessing | **72/85 (84.7%)** | **34** | **4.13%** |

The CRNN candidate made 111 fewer character errors while its whole-plate score stayed at 1/85. The default ensemble uses the **published CRNN**, whole-plate transformer and line reader. It read **51/57 stacked plates** and **21/28 single-line plates** exactly. Layout labels were used to report these counts. The reader infers the layout from pixels.

On the 61 stacked validation crops, PP-OCRv5 read 0/61 exactly when given the whole crop and 39/61 when the upper and lower rows were placed side by side. This comparison motivated row preprocessing.

The CRNN candidate trained on 416 external and 416 sampled original crops per epoch. Validation selected epoch 6 by exact matches, using lower CER to break ties. The transcription selector was fitted separately on the 416 external training crops and 160 original crops sampled with seed 42. On the original 1,709 crops, the published CRNN, six-epoch candidate and ensemble scored 1,634, 1,644 and 1,653 exact reads respectively. [CRNN experiment](scripts/indian_ocr_experiment.py) · [Reader comparison](scripts/compare_plate_readers.py)

## Detection and end-to-end OCR on full photos

Both configurations use the same CCPD-trained YOLOv8n weights and the same OCR ensemble. Predictions are matched to labeled boxes one-to-one in descending confidence order at intersection over union (IoU) ≥ 0.50. Precision divides matches by accepted predictions. Recall and end-to-end exact match divide by **all 85 labeled plates in the 70 test photos**, including misses. [Photo evaluator](scripts/evaluate_indian_pipeline.py)

| Measure | Single original-color pass | Three views with OCR verification |
| --- | ---: | ---: |
| Matched / labeled plates (recall) | 16/85 (18.8%) | 72/85 (84.7%) |
| Matched / predicted boxes (precision) | 16/23 (69.6%) | 72/80 (90.0%) |
| Unmatched predictions | 7 | 8 |
| Missed labeled plates | 69 | 13 |
| Correct box and exact text | **13/85 (15.3%)** | **60/85 (70.6%)** |
| Median detector + OCR time per photo, local CPU | 19.4 ms | 248.5 ms |

Of the default pipeline’s 72 matched boxes, **12 had an incorrect reading**. The other 13 end-to-end failures were missed boxes. On stacked plates, localization rose from 4/57 to 49/57 and exact end-to-end reads rose from 2/57 to 44/57. The timing run used Python 3.12.16 on a local macOS arm64 CPU. Timings include OCR on candidate boxes and exclude image loading and file output.

**Why the baseline missed plates.** Rescanning at confidence 0.01 found that 30 of the 69 misses had a sufficiently overlapping box below the original 0.50 score cutoff. Eight had only partial overlap (0.10 ≤ IoU < 0.50), and 31 had no box reaching IoU 0.10. A validation check held size (640) and confidence (0.50) fixed while changing color. The original view matched 14/88, the color negative matched 48/88 and the grayscale negative matched 13/88. Inversion helped on this sample. On test, the default pipeline’s visually accepted boxes matched 58 plates. Including OCR-confirmed boxes brought that to 72.

The road demo exposed false tracks on lettering. Requiring a digit in any nonempty multiview reading reduced unmatched photo predictions from 11 to 8 when the same test photos were scored again. All 60 exact end-to-end reads were retained. With baseline detection and standalone CRNN recognition, the original and six-epoch CRNN checkpoints scored 0/85 and 1/85 end-to-end respectively.

## Video tracking pilot

Two distinct clips have manually labeled keyframes. A reference track counts as found if any labeled box matches at IoU ≥ 0.50. The evaluator assigns predicted IDs to reference tracks one-to-one for transcription scoring. The denominator includes every readable reference, including missed tracks. Distant vehicles outside the annotations are unscored. [Keyframe labels, sources and evaluator commands](evaluation/video/README.md)

| Clip and stride | Tracks found | Keyframe boxes matched | Observed ID switches | First read exact | Voted read exact | Processed FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Daylight road, every frame | 1/1 | 7/7 | 0 | 1/1 | 1/1 | 7.4 |
| Rain camera, every frame | 0/5 | 0/20 | — | 0/2 | 0/2 | 11.9 |
| Same daylight road, every fifth frame | 1/1 | 6/7 | 2 | 1/1 | 1/1 | 7.4 |

On the two distinct clips at stride 1, the first reading and the voted reading each scored **1/3 readable tracks**. The daylight car kept one ID across all 193 frames. The rainy run produced zero tracks, so continuity could not be assessed. On the unlabeled Bengaluru night clip, the tracker produced zero IDs over 204 processed frames at stride 6. Throughput includes decoding, detection, OCR, tracking and writing the annotated video on the local CPU after model initialization.

The bundled 33-frame webcam replay is derived from the daylight clip. A 29-observation track produced the correct vote. Near the recording boundary, the tracker assigned a second ID with an incorrect reading for three observations. The replay is excluded from the two-clip score. [Demo footage](examples/video/README.md)

## Reproduce the measurements

Install the dependencies as described in the [README](README.md). Run commands from the repository root. Download and unpack WitVix v3 with its original `plates.csv`, `metadata.csv`, `plates/` and `images/`. The original Indian CSV must contain `merged_filename` and `plate_text` and point to the matching crop directory. Configure these paths and download the original CRNN into the explicit path required by the training experiment.

```bash
WITVIX=/path/to/witvix-v3
LOCAL_CSV=/path/to/ccpd/all_plates.csv
LOCAL_CROPS=/path/to/ccpd/all_plates
RUN=results/indian-run

hf download zenitsu09/indian-plate-ocr-model best_plate_ocr_model.pth \
  --revision 5af8c3073f2fb0864afd967e1dfd78c00e50a7fd --local-dir models
python -m scripts.indian_ocr_experiment \
  --local-csv "$LOCAL_CSV" --local-images "$LOCAL_CROPS" --witvix-dir "$WITVIX" \
  --seed 42 --epochs 6 --output "$RUN"
```

Choose a new run directory. The experiment writes `split.csv`, `metrics.json` and a selected `candidate.pth` when validation improves. For evaluation of the packaged readers without training, use `--epochs 0` to generate the same split and the original CRNN scores.

```bash
python -m scripts.compare_plate_readers \
  --local-csv "$LOCAL_CSV" --local-images "$LOCAL_CROPS" --witvix-dir "$WITVIX" \
  --split "$RUN/split.csv" --report "$RUN/reader-comparison.json"

python -m scripts.evaluate_indian_pipeline \
  --witvix-dir "$WITVIX" --split "$RUN/split.csv" --partition test \
  --reader combined --detector compare --output "$RUN/detection-test.json"

python -m scripts.evaluate_indian_pipeline \
  --witvix-dir "$WITVIX" --split "$RUN/split.csv" --partition validation \
  --reader combined --detector compare --audit-views --output "$RUN/detection-validation.json"

python -m scripts.track_plates examples/video/road.mp4 --output results/road-pilot
python -m scripts.evaluate_plate_tracks evaluation/video/road.csv results/road-pilot
```

To reproduce the selector fit, replace `--report "$RUN/reader-comparison.json"` with `--fit-weights "$RUN/reader_weights.json"`. Evaluation uses the [packaged coefficients](scripts/reader_weights.json). To measure the six-epoch CRNN alone on full photos, use `--reader crnn --detector baseline --checkpoint "$RUN/candidate.pth"` in the photo evaluator.
