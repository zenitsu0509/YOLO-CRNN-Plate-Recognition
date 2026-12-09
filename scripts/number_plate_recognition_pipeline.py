import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision import transforms
import torch.nn as nn
from ultralytics import YOLO
import os
import sys

# --- 1. OCR Model (CRNN) ---
# This architecture must be identical to the one used for training the OCR model.
class CRNN(nn.Module):
    def __init__(self, vocab_size, hidden_size=256):
        super(CRNN, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d((2, 1)),
            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d((2, 1)),
            nn.Conv2d(512, 512, 2, 1, 0), nn.BatchNorm2d(512), nn.ReLU(True)
        )
        with torch.no_grad():
            dummy_input = torch.zeros(1, 3, 32, 128)
            cnn_out = self.cnn(dummy_input)
            b, c, h, w = cnn_out.size()
            feature_size = c * h
        
        self.rnn = nn.LSTM(feature_size, hidden_size, bidirectional=True, num_layers=2, batch_first=True, dropout=0.5)
        self.classifier = nn.Linear(hidden_size * 2, vocab_size)

    def forward(self, x):
        conv = self.cnn(x)
        b, c, h, w = conv.size()
        conv = conv.contiguous().view(b, c * h, w)
        conv = conv.permute(0, 2, 1)
        rnn_out, _ = self.rnn(conv)
        output = self.classifier(rnn_out)
        return output

def decode_prediction(preds, idx_map):
    preds = torch.softmax(preds, 2)
    preds = torch.argmax(preds, 2)
    preds = preds.detach().cpu().numpy()
    decoded_texts = []
    for pred in preds:
        sequence = []
        for i in range(len(pred)):
            char_index = pred[i]
            if char_index != 0 and (i == 0 or char_index != pred[i-1]):
                sequence.append(idx_map.get(char_index, '?'))
        decoded_texts.append("".join(sequence))
    return decoded_texts

class OCRModel:
    def __init__(self, model_path):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
        except FileNotFoundError:
            print(f"Error: OCR Model file not found at '{model_path}'")
            sys.exit(1)

        char_map = checkpoint['char_map']
        self.idx_map = {v: k for k, v in char_map.items()}
        vocab_size = len(char_map) + 1

        self.model = CRNN(vocab_size).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((32, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
        print(f"OCR Model loaded successfully from {model_path} on {self.device}.")

    def predict(self, image_np):
        image_tensor = self.transform(image_np).unsqueeze(0).to(self.device)
        with torch.no_grad():
            output = self.model(image_tensor)
        predicted_text = decode_prediction(output, self.idx_map)
        return predicted_text[0]

# --- 2. Number Plate Detector (YOLO) ---
class NumberPlateDetector:
    def __init__(self, model_path, confidence_threshold=0.5):
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        print(f"YOLO Detector loaded successfully from {model_path}.")

    def detect_plates(self, image_path):
        image = cv2.imread(image_path)
        if image is None:
            print(f"Error: Could not load image from {image_path}")
            return None, []
        
        results = self.model(image, conf=self.confidence_threshold)
        
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    confidence = box.conf[0].cpu().numpy()
                    detections.append({'bbox': (x1, y1, x2, y2), 'confidence': float(confidence)})
        
        return image, detections

# --- 3. Main Pipeline ---
def main(yolo_model_path, ocr_model_path, image_path, output_dir="results", *, reader_class=OCRModel,
         show=True, detector_mode="baseline"):
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.plate_detection import PlateDetector, annotate

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Unreadable vehicle photo: {image_path}")
    detector = PlateDetector(yolo_model_path)
    results = detector.read(image, reader_class(ocr_model_path), detector_mode)
    accepted = [r for r in results if r.decision != "rejected"]
    print(f"Found {len(accepted)} potential number plates in {os.path.basename(image_path)}.")
    for result in accepted:
        print(f"BBox={tuple(map(int, result.bbox))}, Conf={result.confidence:.2f}, "
              f"Accepted by {result.decision}, Predicted Text='{result.text}'")

    annotated = annotate(image, results, (0, 0, 255))
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"pipeline_{os.path.basename(image_path)}")
    if not cv2.imwrite(output_path, annotated):
        raise OSError(f"Could not save annotated photo to {output_path}")
    print(f"Saved final annotated image to: {output_path}")
    if show:
        cv2.imshow('Number Plate Recognition', annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Detect and read plates in a vehicle photo.")
    parser.add_argument('image', help="Path to a full vehicle photo")
    parser.add_argument('--ocr', choices=['indian', 'crnn', 'ccpd'])
    parser.add_argument('--checkpoint', help="Override the OCR weights for the selected architecture")
    parser.add_argument('--detector', choices=['baseline', 'multiview'])
    parser.add_argument('--output-dir', default='results')
    parser.add_argument('--show', action='store_true', help="Also open the image in a desktop window")
    args = parser.parse_args()
    if not os.path.isfile(args.image):
        parser.error(f"Image does not exist: {args.image}")
    override = args.checkpoint or os.environ.get('PLATE_OCR_CHECKPOINT')
    mode = args.ocr or ('crnn' if override else 'indian')
    detector_mode = args.detector or ('multiview' if mode == 'indian' else 'baseline')
    if detector_mode == 'multiview' and mode != 'indian':
        parser.error('Multi-view verification requires the combined Indian OCR reader.')
    if mode == 'ccpd':
        reader = OCRModel
        default_checkpoint = 'models/best_ocr_model.pth'
    else:
        if not __package__:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        if mode == 'indian':
            from scripts.plate_reader import PlateReader as reader
        else:
            from scripts.indian_ocr import OCRModel as reader
        default_checkpoint = override or 'models/best_plate_ocr_model.pth'
    main('models/yolov8_3e.pt', args.checkpoint or default_checkpoint, args.image,
         args.output_dir, reader_class=reader, show=args.show, detector_mode=detector_mode)
