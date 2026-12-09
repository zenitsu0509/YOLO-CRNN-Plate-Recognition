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
| Video tracking | Select **Run road car demo** for the 193-frame clip or **Run webcam replay** for the 33-frame recording. You can also upload footage or record with the camera, stop recording, then select **Track plates**. Download the annotated video and per-track CSV. |

The detector and demo files ship with the repository. The first run needs internet access to fetch the Indian CRNN and checksum-verified ONNX reader assets. Subsequent inference can use the local copies. Camera capture requires browser permission on localhost or HTTPS. [Image credits](images/indian/CREDITS.md) · [Video credits and replay details](examples/video/README.md)

## Benchmark results

The two full-photo columns use the same YOLO weights, OCR ensemble and test photos. The baseline runs YOLO once on the original image. The default adds two inverted views and OCR verification.

| Measure on full vehicle photos | Single pass | Default pipeline |
| --- | ---: | ---: |
| Plate localization at IoU ≥ 0.50 | 16/85 (18.8%) | 72/85 (84.7%) |
| Detection precision | 16/23 (69.6%) | 72/80 (90.0%) |
| Correct box and exact registration | 13/85 (15.3%) | 60/85 (70.6%) |
| Median time per photo, local CPU | 19.4 ms | 248.5 ms |

On the **85 labeled crops**, the ensemble made **34 character edits across 823 reference characters (4.13% CER)**. In the **video pilot**, it tracked the daylight car across all 193 frames and missed all five annotated tracks in the rainy traffic clip. The photo benchmark primarily covers commercial vehicles. The car, scooter and webcam examples demonstrate the interface. [Benchmark methods, comparisons and reproduction](BENCHMARKS.md) · [Machine-readable results](evaluation/results.json)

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
