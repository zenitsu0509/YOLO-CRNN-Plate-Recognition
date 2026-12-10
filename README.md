# Indian number plate detection, recognition and tracking

Find and read Indian vehicle registrations in photos and follow them across video frames. A YOLOv8n detector trained on CCPD proposes plate locations. Three OCR readers handle single-line and stacked registrations, and ByteTrack groups repeated sightings into a final reading for each track.

On **70 held-out Indian truck photos containing 85 labeled plates**, the default pipeline located **72/85** and correctly located **and** transcribed **60/85**. Given the labeled crops directly, the same OCR ensemble read **72/85** exactly.

## Run the demo

From the repository root, use Python 3.12 and open the local address printed by Gradio.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python gradio_app.py
```

| Gradio tab | Try it |
| --- | --- |
| Vehicle photo | Choose the Maruti Suzuki Celerio, Honda Activa scooter or commercial truck to see detected boxes and readings. |
| Plate crop | Choose a matching crop or upload your own to test OCR independently of detection. |
| Video tracking | Select **Run road car demo** for the 193-frame clip or **Run webcam replay** for the 33-frame recording. You can also upload footage or record with the camera, stop recording, then select **Track plates**. Select **Recover small yellow plates** for distant commercial registrations. Download the annotated video and per-track CSV. |

The detector and demo files ship with the repository. The first run needs internet access to fetch the Indian CRNN and checksum-verified ONNX reader assets. Subsequent inference can use the local copies. Camera capture requires browser permission on localhost or HTTPS. [Image credits](images/indian/CREDITS.md) · [Video credits and replay details](examples/video/README.md)

## Test-set results

These scores use the fixed WitVix v3 test partition of 70 Indian truck photos with 85 labeled plates. The test registrations are disjoint from the model-development partitions. A localized plate counts at intersection over union (IoU) ≥ 0.50. An end-to-end success also requires the complete registration to match. [Test manifest](evaluation/witvix-v3-test.txt)

| Current configuration | Localization recall | Detection precision | Exact end-to-end reads |
| --- | ---: | ---: | ---: |
| Default Indian photo pipeline | 72/85 (84.7%) | 72/80 (90.0%) | **60/85 (70.6%)** |
| Small-yellow detector, single-frame stage | 75/85 (88.2%) | 75/85 (88.2%) | **58/85 (68.2%)** |

Given the 85 labeled crops directly, the OCR ensemble read **72/85** exactly and made **34 character edits across 823 reference characters (4.13% CER)**. On a separate local sample of 1,000 Chinese CCPD photos, the raw YOLO detector localized 1,000/1,000 reference boxes with six extra predictions. Those CCPD results measure source-domain localization. [Benchmark methods and reproduction](BENCHMARKS.md) · [Machine-readable scores](evaluation/test-results.json)

On an external RideSafe-400 sample, the small-yellow tracker matched **0/302 annotated motorcycle plate boxes** across 72 labeled frame positions in three clips. The median reference plate was 16.4 pixels tall. [Video test protocol and per-clip results](BENCHMARKS.md#external-video-evaluation-on-ridesafe-400)

On three additional held-out RideSafe clips, the experimental tiled mode matched **24/191** labeled plate boxes, including **2/156** below 20 pixels. The prior small-yellow mode matched 0/191 on these same clips. [Size breakdown and unmatched outputs](BENCHMARKS.md#results-on-the-preselected-clips)

A zoomed-region experiment with the same CCPD weights raised small-plate matches to 10/156 on those development clips. On three fresh clips, both modes matched 0/113 small plates. The experiment remains benchmark-only. [Fresh-clip results and false detections](BENCHMARKS.md#sub-20-pixel-plates-on-fresh-clips)

The road and rainy demo clips were used during development. Their before-and-after results document changes to the tracker. [Development comparison](evaluation/video/README.md#small-yellow-plate-recovery)

## Run from the command line

```bash
python -m scripts.number_plate_recognition_pipeline images/indian/maruti-celerio.jpg
python -m scripts.track_plates examples/video/road.mp4 --output results/road
python -m scripts.evaluate_plate_tracks evaluation/video/road.csv results/road
```

The image command writes an annotated photo under `results/`. Each video run takes a fresh output directory and writes `annotated.mp4`, `observations.csv`, `tracks.csv` and `run.json`. For the original single-pass detector, add `--detector baseline` to the image command. To run the earlier Chinese-plate pipeline, use `python -m scripts.number_plate_recognition_pipeline images/image1.jpg --ocr ccpd`. [Architecture and inference modes](ARCHITECTURE.md)

## Models and data

| Component | Training data or model source |
| --- | --- |
| YOLOv8n plate detector | Three epochs on [CCPD detection data](https://huggingface.co/datasets/zenitsu09/ccpd-yolo-detection). [Training notebook](notebook/train_yolov8_model.ipynb) |
| Indian CRNN with CTC loss | [Original Indian crop dataset](https://huggingface.co/datasets/zenitsu09/indian-number-plate), [training notebook](notebook/train_ocr_model.ipynb) and [published checkpoint](https://huggingface.co/zenitsu09/indian-plate-ocr-model). |
| Additional OCR readers | [FastPlateOCR CCT-S v2](https://github.com/ankandrew/fast-plate-ocr) and [English PP-OCRv5 mobile](https://huggingface.co/PaddlePaddle/en_PP-OCRv5_mobile_rec) via a [PaddleOCR ONNX export](https://huggingface.co/monkt/paddleocr-onnx). |
| Indian truck evaluation and OCR adaptation | [WitVix v3 sample and CC BY-NC 4.0 terms](https://www.kaggle.com/datasets/witvixsystem/indian-truck-license-plates-sample). The [archived experiment](https://huggingface.co/zenitsu09/indian-plate-ocr-model/tree/5af8c3073f2fb0864afd967e1dfd78c00e50a7fd/experiments/witvix-v3) includes the six-epoch CRNN candidate, selector weights and crop reports. The default ensemble uses the original Indian CRNN. |
