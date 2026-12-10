# Architecture

Photos and sampled video frames share a detector and OCR reader. A supplied plate crop enters at the reader so that OCR quality can be measured independently. Video adds a tracker and a vote over repeated readings. [Demo and CLI](README.md) · [Benchmarks](BENCHMARKS.md)

```mermaid
flowchart TD
    photo["Vehicle photo"] --> detector["YOLOv8n on three image views"]
    video["Sampled video frame"] --> detector
    detector --> merge["Merge boxes in original frame coordinates"]
    merge --> crop["Crop original-color pixels with padding"]
    crop --> readers["Indian CRNN, FastPlateOCR and PP-OCRv5"]
    direct["Supplied plate crop"] --> readers
    readers --> select["Select one complete transcription"]
    select --> cropout["Crop result for direct input"]
    select --> verify["Check box evidence and transcription"]
    merge --> verify
    verify --> annotated["Accepted boxes and readings for a photo"]
    verify --> track["ByteTrack association across video frames"]
    track --> vote["Vote among accepted readings for each ID"]
    vote --> export["Annotated video and track exports"]
```

## Localization

All three views use the same CCPD-trained YOLOv8n checkpoint. These are inference settings. [Detector implementation](scripts/plate_detection.py) · [Detector training](notebook/train_yolov8_model.ipynb)

| View | YOLO input size | Minimum proposal confidence |
| --- | ---: | ---: |
| Original color | 640 | 0.10 |
| Inverted color | 640 | 0.015 |
| Inverted color with height divided by 1.4 | 800 | 0.015 |

`PlateDetector.candidates` maps the boxes back to the original frame and applies non-maximum suppression at intersection over union (IoU) 0.45. It refines each surviving box by averaging the coordinates of neighbors at IoU ≥ 0.55, weighted by confidence. The reader sees original-color pixels with 5% padding per side, clipped to the image boundary.

A box has sufficient visual support if its confidence reaches 0.70 or if two views each score at least 0.35. A weaker box can pass when a supporting FastPlateOCR or PP-OCRv5 reading scores at least 0.88 and the selected text either matches a common registration format or has support from two reader families. Multiple PP-OCRv5 preprocessing variants count as one family.

Every nonempty transcription from the multiview detector must contain a digit. This rejects painted words such as *KASHMIR* on the road car’s rear window. A visually strong box with an empty reading can still count as a localization. The detector records the decision as `yolo`, `ocr` or `rejected`.

## Recognition

| Reader | Input and output |
| --- | --- |
| Indian CRNN | A 160 × 32 crop passes through a convolutional encoder and bidirectional LSTM. CTC decoding collapses repeats and removes blanks to produce one sequence across the width. |
| FastPlateOCR CCT-S v2 | A compact convolutional transformer reads the whole crop at 128 × 64 and predicts the registration in character positions. |
| English PP-OCRv5 mobile | A variable-width line recognizer handles the whole crop and a contrast-enhanced inset. For sufficiently tall crops (width/height < 3.2), it also tries upper and lower rows separately and unfolded into a single line. |

The line reader uses the midpoint and a low-stroke region near the center as possible row boundaries. Reading rows in order preserves the character sequence on stacked plates. All layout decisions use image pixels. [Reader and preprocessing](scripts/plate_reader.py) · [CRNN and decoder](scripts/indian_ocr.py)

The selector ranks complete candidate strings using a common-format feature, confidence and agreement from each reader family, edit similarity and support across PP-OCRv5 variants. Its 12 fitted weights are shared by the image and video paths. A common format helps a candidate, while a less common registration can still win. [Selector](scripts/reader_selection.py) · [Fitted weights](scripts/reader_weights.json) · [Fitting procedure](scripts/compare_plate_readers.py)

## Tracking and exports

Each video starts a fresh ByteTrack instance. Accepted detections enter the high-confidence association stage. Rejected candidates below the high threshold can still bridge an existing track if they clear the low threshold. Only accepted, nonempty readings vote. The most frequent complete string wins for each ID, with ties resolved by the earliest observation. [Tracker and writer](scripts/track_plates.py)

For distant commercial vehicles, the video CLI and Gradio offer an optional small-yellow-plate mode. It adds two color-inverted YOLO views with frame height multiplied by 1.5 and 2.0, evaluated at sizes 960 and 800 respectively. The second view is mirrored horizontally. Boxes are mapped back to source coordinates and join the usual merge only when at least 45% of their pixels fall within the yellow HSV range. OCR reads the original frame.

A weak candidate with detector confidence ≥ 0.05, a yellow background and OCR showing a letter and at least two digits can gain the `temporal` decision. It must overlap an eligible proposal from the preceding sampled frame at IoU ≥ 0.35. Only common-format readings from these temporally confirmed boxes vote. The history resets on an empty set of eligible boxes and at the start of every video. [Paired video evaluation](evaluation/video/README.md#small-yellow-plate-recovery)

The experimental video CLI option `--tiled-plates` adds overlapping, color-transformed tiles to the small-yellow path. It maps each tile detection back to source coordinates, suppresses duplicates at tile boundaries and uses adjacent-frame evidence for weak boxes. Each clip has its own tile history. [Tiled implementation](scripts/tiled_plate_detection.py) · [Held-out evaluation](BENCHMARKS.md#results-on-the-preselected-clips)

The small-plate benchmark also evaluates a region-zoom branch. MSER locates reflective patches in the source frame. The CCPD model verifies enlarged crops, and the evaluator adds a box only after repeated confirmation and a duplicate check against the tiled tracker. This branch runs in the paired evaluator. [Fresh-clip benchmark](BENCHMARKS.md#sub-20-pixel-plates-on-fresh-clips)

| Output file | Contents |
| --- | --- |
| `annotated.mp4` | Silent video with boxes, IDs and the leading reading at each sampled frame. |
| `observations.csv` | Source frame number (zero-based), track ID, box in source pixels, raw detector confidence, decision and accepted text. |
| `tracks.csv` | First/last source frame, observation and reading counts, first nonempty reading and final voted text for each ID. |
| `run.json` | Detector mode, source FPS, stride, source and processed frame counts, track count, elapsed time and processed FPS. |

The CLI expects constant-frame-rate video. At stride 5 it processes every fifth frame and writes the annotated video at one fifth of the source frame rate. The Gradio camera path processes a completed recording and re-encodes the result for browser playback. [Gradio app](gradio_app.py)

## Model selection and inference modes

The original Indian CRNN supplies the CRNN candidate in the default ensemble. A separate six-epoch experiment trained that model with CTC loss on WitVix truck crops mixed with original Indian examples. Validation selected epoch 6. The experimental checkpoint is available for standalone comparisons. The detector weights stayed fixed throughout the Indian comparisons. [OCR experiment](scripts/indian_ocr_experiment.py) · [Archived checkpoint and reports](https://huggingface.co/zenitsu09/indian-plate-ocr-model/tree/5af8c3073f2fb0864afd967e1dfd78c00e50a7fd/experiments/witvix-v3)

| Entry point | Default behavior or override |
| --- | --- |
| Gradio and Indian image CLI | Multiview YOLO and the three-reader ensemble. The crop tab bypasses detection. |
| Image CLI with `--detector baseline` | One original-color pass at size 640 and confidence 0.50, with five pixels of crop padding. The default Indian reader remains the ensemble. |
| Image CLI with `--ocr crnn` or just `--checkpoint PATH` | Standalone Indian CRNN and baseline detection. Set `PLATE_OCR_CHECKPOINT=PATH` when launching Gradio to use this configuration there. |
| Image CLI with `--ocr ccpd` | Single-pass detector with the bundled Chinese-plate CRNN. The [historical CCPD report](ccpd_evaluation_results.json) covers this workflow. |
| Video CLI | Multiview YOLO, the default Indian ensemble and ByteTrack, with configurable frame stride and optional `--small-yellow-plates` recovery. |
