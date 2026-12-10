# Benchmarks and results

The evaluation measures three different tasks. Crop OCR starts from a supplied plate box. Full-photo evaluation requires the system to find the box before it can earn credit for a reading. Video evaluation checks whether the same vehicle keeps its ID and whether its final registration is correct. [Current test results in JSON](evaluation/test-results.json) · [Historical experiments](evaluation/results.json) · [Pipeline architecture](ARCHITECTURE.md)

## Current results on the test data

| Dataset and task | Predictions evaluated | Absolute result |
| --- | --- | ---: |
| WitVix v3 full Indian photos, default pipeline | 80 accepted boxes across 70 photos | 72/85 plates localized, 72/80 precision, **60/85 exact end-to-end** |
| Same WitVix photos, small-yellow single-frame stage | 85 accepted boxes across 70 photos | 75/85 plates localized, 75/85 precision, **58/85 exact end-to-end** |
| WitVix v3 supplied plate crops, combined reader | 85 transcriptions | 72/85 exact, 34/823 character edits (4.13% CER) |
| Local CCPD detector test sample, raw YOLOv8n | 1,006 predictions on 1,000 distinct photos | 1,000/1,000 plates localized, 1,000/1,006 precision (99.4%) |
| RideSafe-400 external video sample, small-yellow tracker | 360 decoded frames, 72 annotated frame positions | **0/302** motorcycle plate boxes matched at IoU ≥ 0.50 |

The extra detector views found three more Indian plates but yielded two fewer exact end-to-end reads and two more unmatched predictions. Temporal confirmation and ByteTrack require successive frames of the same scene. Each WitVix photo was evaluated independently. The detector and OCR weights and all inference settings were held fixed.

The [test manifest](evaluation/witvix-v3-test.txt) lists all 85 crop IDs. The 70 test photos had zero overlap with training or validation by filename, image content SHA-256, or registration. The 70 registrations also had zero overlap with the original Indian training pool. The same partition has been evaluated across project iterations.

The separate CCPD run used all 1,000 JPEGs in the local `1k_test_img/` directory, each with distinct file content. The ground-truth rectangle comes from the CCPD filename. YOLO used a single color view at input size 640, confidence ≥ 0.50 and box IoU ≥ 0.50, with at most one matching prediction per image. All six extra boxes count against precision. This is a Chinese source-domain detector check. The local folder does not include the original detector's training manifest for an independent overlap audit. [CCPD evaluator](scripts/evaluate_ccpd_detection.py)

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

## Historical detector ablation on the WitVix test photos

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

## External video evaluation on RideSafe-400

The three clips in this evaluation are external to the project's training and tuning. We selected indices 0, 24 and 49 in the lexicographically sorted list of 50 MP4s in `videoset1_videos_part1.zip`, before running inference. Each window contains the center 120 consecutive source frames (690 through 809). Each starts with a fresh ByteTrack instance and uses the frozen small-yellow video pipeline at stride 1. Lossless extraction is verified against a hash of the decoded source pixels. These clips form a fixed external sample. We did not establish membership in the publisher's official test partition. [Dataset authors and annotation schema](https://github.com/dash-cop/DashCop/blob/main/RideSafe/README.md) · [Pinned public release used here](https://huggingface.co/datasets/pangjing/RideSafe-400/tree/658bb82cd21909201014cc8752c33135f0650183)

CVAT annotations mark visible motorcycle plate boxes every fifth frame. We scored all 24 annotated frame positions per window, including frames with zero reference plates. One prediction can match one reference at IoU ≥ 0.50. These XML files represent each visible plate box with a separate track ID. The selected windows contain no complete reference registration. They support a frame-level localization score for the tracking pipeline. ID continuity and OCR accuracy are unscored.

| Clip | Annotated frames | Reference plate boxes | Matched at IoU ≥ 0.50 | Tracker boxes on annotated frames |
| --- | ---: | ---: | ---: | ---: |
| `20211109123408_0060` | 24 | 132 | 0 | 0 |
| `20211109155657_0060` | 24 | 0 | 0 | 1 |
| `20211125115351_0060` | 24 | 170 | 0 | 5 |
| **Total** | **72** | **302** | **0** | **6** |

Frame-level localization recall was **0/302** on this sample. The 302 boxes are repeated observations across frames. Their median height was 16.4 source pixels and 208 were under 20 pixels tall. The WitVix test boxes had a median height of 78 pixels. Six tracker outputs on annotated frames matched none of the labeled motorcycle plates. The release focuses on motorcycles, so other vehicle plates can be outside its labels.

To repeat the sample, unpack the video part and `videoset1_xml_annots_with_rider_motor_poly.zip` from the pinned release. Point each argument at the directory containing the corresponding MP4 or XML files.

```bash
mkdir -p results
python -m scripts.evaluate_ridesafe_windows \
  --videos /path/to/videoset1_videos_part1 \
  --annotations /path/to/videoset1_xml_annots_with_rider_motor_poly \
  --output results/ridesafe-windows.json
```

## Why the RideSafe boxes were missed

We traced the five-view detector on every annotated frame position in the original three windows. At the configured proposal thresholds, YOLO returned 71 boxes before the project’s color filter and cross-view merge. **None overlapped any of the 302 reference observations at even IoU 0.10.** After merging there were 30 proposals, of which two passed the single-frame acceptance checks. Neither matched a reference. The full tracker had six outputs on the annotated frames and zero matches at IoU 0.50. A separate five-view rescan at YOLO confidence 0.001 produced 811 raw boxes and still matched 0/302 at IoU 0.50. The missing localization starts upstream of OCR and tracking. [Stage audit](scripts/audit_ridesafe_proposals.py)

In the original-color pass, a 2560-pixel-wide frame is resized to 640. The median 16.4-pixel-tall label therefore occupies about four pixels in that view. Only 15/302 reference boxes pass the existing yellow-background check. That check applies to the two supplementary views and to weak temporal proposals. The three ordinary views also failed to localize these plates.

### Tiled detector experiment

We kept the CCPD checkpoint and the OCR weights fixed. The experimental video mode reuses the small-yellow pipeline and scans overlapping tiles with the same YOLO model. At 2560 × 1440 it uses a 6-column by 4-row grid. A tile is approximately 503 × 425 pixels before the 640-pixel model resize. A 16-pixel-high source plate therefore occupies about 20 model pixels in a tile, compared with four on the original full-frame pass. It maps bright, low-saturation areas toward the blue background familiar to the CCPD detector and preserves dark-stroke detail in the transformed view. It checks candidate geometry and contrast in the original frame. A tile candidate needs either confidence ≥ 0.50 or overlap ≥ 0.35 with a plausible tile proposal from the preceding sampled frame. A predicted box can be localized even when the crop has no reliable transcription. OCR uses the original colors. [Tile inference](scripts/tiled_plate_detection.py)

The original windows were used to develop this experiment. For evaluation, we fixed three separate video names from `videoset2_videos_part1.zip` before inspecting frames or labels. We sorted filenames, excluded capture times within ten minutes of the original clips, then selected across the list at the one-eighth, one-half and seven-eighths positions, also enforcing ten minutes between selections. Each method processed the same central 120 consecutive frames of each video. The decoded frame hashes and annotation hashes are recorded for both runs. The three windows are a project-held-out sample from the same release. Their membership in the publisher's official test partition is unverified.

### Results on the preselected clips

| Clip | Labeled boxes | Previous matches | Tiled matches | Tiled matches below 20 px | Output boxes, previous / tiled |
| --- | ---: | ---: | ---: | ---: | ---: |
| `20211125085940_0060` | 98 | 0 | 21 | 0/74 | 7 / 42 |
| `20211125120945_0060` | 10 | 0 | 0 | 0/10 | 1 / 8 |
| `20211125132906_0060` | 83 | 0 | 3 | 2/72 | 17 / 28 |
| **Total** | **191** | **0** | **24** | **2/156** | **25 / 78** |

On the held-out clips, localization recall was 0.0% for the previous mode and 12.6% for tiled inference at IoU ≥ 0.50. At heights of at least 20 pixels, the tiled pipeline matched 22/35 boxes. Exact end-to-end reads on frame annotations with complete registration text were 0/23 and 5/23, respectively. Unmatched outputs on annotated frames went from 25 to 54. The labels cover motorcycle plates. Unmatched outputs can include plates on other vehicle types. The tiled mode is opt-in because recall below 20 pixels remained 1.3%, unmatched outputs increased, and a full-size frame requires up to 24 extra detector inputs.

On rerunning the original development windows, tiled inference matched 1/302 boxes, including 1/208 below 20 pixels, and produced 88 outputs on annotated frames. The previous mode had zero matches and six outputs. Counts refer to repeated frame observations. [Per-clip results, hashes and audit](evaluation/ridesafe-small-plates.json)

To run this experimental mode on a local video, use `python -m scripts.track_plates traffic.mp4 --tiled-plates --output results/traffic-tiles` with a fresh output directory. To reproduce the audit, use the original Set 1 directories. For the held-out comparison, use the Set 2 video part and the corresponding Set 2 XML archive. Each argument should point to the folder containing the MP4s or XMLs.

```bash
mkdir -p results
python -m scripts.audit_ridesafe_proposals --videos /path/to/videoset1_videos_part1 \
  --annotations /path/to/videoset1_xml_annots_with_rider_motor_poly --output results/ridesafe-audit.json
for mode in small-yellow tiled; do
  python -m scripts.evaluate_ridesafe_windows --cohort held-out --detector "$mode" \
    --videos /path/to/videoset2_videos_part1 --annotations /path/to/videoset2_xml_annots_with_rider_motor_poly \
    --output "results/ridesafe-held-out-$mode.json"
done
```

## Sub-20-pixel plates on fresh clips

The tiled tracker found **2/156** small motorcycle plate observations on its earlier Set 2 sample. The median small plate was **9.1 source pixels** tall, equivalent to about 2.3 pixels in the ordinary 640-wide full-frame input. The five full-frame views yielded zero matching proposals at IoU ≥ 0.50. Combining them with all tile proposals yielded five matches at IoU ≥ 0.50, six at IoU ≥ 0.25 and seven at IoU ≥ 0.10. The single-frame tile appearance check retained all five strict matches. Four of the five remained eligible to start tracks after temporal confirmation. ByteTrack emitted two matching observations. In 151 of the 156 cases, neither proposal path supplied a box at the scoring threshold.

We evaluated an additional search over bright regions detected by OpenCV MSER. It ranks up to 50 regions per frame using local contrast, character-scale edges and nearby red pixels. The same frozen CCPD model examines zoomed original-color crops. The branch needs two confirmations on the same region within 12 frame intervals and current-frame pixel support before adding a box. It preserves all tiled outputs, suppresses overlapping additions and leaves new transcriptions empty. On the three Set 2 development clips it increased small matches from **2/156 to 10/156**, with **54 unmatched outputs** in both runs. All eight additional small matches came from one predicted track in one clip. All-size matches rose from 24/191 to 33/191. Both runs read 5/23 text-labeled observations exactly.

Before testing, we selected three new capture times from Set 3 by filename and froze the candidate settings. Each capture is at least ten minutes from the other selections and the six earlier clips. We processed the center 120 consecutive frames of each clip, reset tracking at each window and scored all 72 annotated frame positions, including empty frames. An observation counts once per annotated frame at one-to-one IoU ≥ 0.50. Plate height comes from the source annotation. These windows form a project holdout. Membership in an official publisher test split is unverified.

| Fresh clip | References under 20 px | Tiled small matches | With zoom | All-size matches, tiled / with zoom | Unmatched outputs, tiled / with zoom |
| --- | ---: | ---: | ---: | ---: | ---: |
| `20211111162135_0060` | 54 | 0 | 0 | 0 / 0 | 22 / 22 |
| `20220809140229_0060` | 6 | 0 | 0 | 0 / 0 | 23 / 27 |
| `20220809151403_0060` | 53 | 0 | 0 | 0 / 0 | 63 / 63 |
| **Total** | 113 | 0 | 0 | 0 / 0 | 108 / 112 |

The fresh clips contain 113 small observations out of 118 motorcycle plate boxes. The median small plate was 6.0 pixels tall. The region shortlist covered 82/113 small observations at IoU ≥ 0.50. On the labeled frames, YOLO verified zero of those regions even at the 0.035 proposal threshold. Small-plate recall was 0/113 with tiled inference and 0/113 with the supplement. The fresh windows contain no complete registration strings eligible for exact-read scoring.

Unmatched outputs rose from 108 to 112. All four additional boxes belonged to one roadside sign. A separate candidate followed a real passenger-car plate on 23 labeled frames. The tiled tracker already covered it and duplicate suppression removed all 23 additions. The supplement failed the fresh-clip acceptance criterion and is available in the benchmark evaluator only. [Per-clip results, proposal audits and hashes](evaluation/ridesafe-region-zoom.json) · [Region detector](scripts/region_plate_detection.py)

Use the corresponding Set 2 directories with `--cohort development --audit-proposals` to replay the diagnosis. The paired Set 3 test runs from the repository root.

```bash
python -m scripts.evaluate_ridesafe_regions --cohort fresh --audit-proposals \
  --videos /path/to/videoset3_videos_part1 \
  --annotations /path/to/videoset3_xml_annots_with_rider_motor_poly \
  --output results/ridesafe-region-zoom.json
```

## Development video comparisons

Two distinct clips have manually labeled keyframes. A reference track counts as found if any labeled box matches at IoU ≥ 0.50. The evaluator assigns predicted IDs to reference tracks one-to-one for transcription scoring. The denominator includes every readable reference, including missed tracks. Distant vehicles outside the annotations are unscored. [Keyframe labels, sources and evaluator commands](evaluation/video/README.md)

| Clip and stride | Tracks found | Keyframe boxes matched | Observed ID switches | First read exact | Voted read exact | Processed FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Daylight road, every frame | 1/1 | 7/7 | 0 | 1/1 | 1/1 | 7.4 |
| Rain camera, every frame | 0/5 | 0/20 | — | 0/2 | 0/2 | 11.9 |
| Same daylight road, every fifth frame | 1/1 | 6/7 | 2 | 1/1 | 1/1 | 7.4 |

On the two distinct clips at stride 1, the first reading and the voted reading each scored **1/3 readable tracks**. The daylight car kept one ID across all 193 frames. The rainy run produced zero tracks, so continuity could not be assessed. On the unlabeled Bengaluru night clip, the tracker produced zero IDs over 204 processed frames at stride 6. Throughput includes decoding, detection, OCR, tracking and writing the annotated video on the local CPU after model initialization.

A paired follow-up enabled the optional small-yellow-plate mode on both complete videos. Rainy-clip localization rose from 0/5 to 4/5 tracks (14/20 keyframe boxes), with 1/2 readable tracks transcribed exactly. Four of the eight predicted IDs had no match to a labeled keyframe. The daylight car retained one ID and its correct reading. Recovery processed 4.6 FPS on rain and 4.2 FPS on daylight, compared with 11.9 and 7.4 FPS in the default mode. The rainy clip informed the settings. [Per-track diagnosis and reproduction](evaluation/video/README.md#small-yellow-plate-recovery)

The bundled 33-frame webcam replay is derived from the daylight clip. A 29-observation track produced the correct vote. Near the recording boundary, the tracker assigned a second ID with an incorrect reading for three observations. The replay is excluded from the two-clip score. [Demo footage](examples/video/README.md)

## Reproduce the measurements

For the current Indian test results, only the unpacked WitVix v3 release, the packaged manifest and the inference models are needed. The second command evaluates the video mode’s detector on individual photos.

```bash
mkdir -p results
python -m scripts.evaluate_indian_pipeline --witvix-dir /path/to/witvix-v3 \
  --reader combined --detector multiview --score-crops --output results/witvix-test.json
python -m scripts.evaluate_indian_pipeline --witvix-dir /path/to/witvix-v3 \
  --reader combined --detector small-yellow --output results/witvix-small-yellow-test.json
python -m scripts.evaluate_ccpd_detection /path/to/1k_test_img --output results/ccpd-box-test.json
```

### Reproduce the historical training and ablation runs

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
