import os

import cv2
import gradio as gr
import numpy as np
from scripts.plate_detection import PlateDetector, annotate

from scripts.indian_ocr import OCRModel
from scripts.plate_reader import PlateReader

YOLO_MODEL_PATH = 'models/yolov8_3e.pt'
OCR_MODEL_PATH = os.environ.get('PLATE_OCR_CHECKPOINT')

# Load models once
print("Loading models...")
detector = PlateDetector(YOLO_MODEL_PATH)
ocr = OCRModel(OCR_MODEL_PATH) if OCR_MODEL_PATH else PlateReader("models/best_plate_ocr_model.pth")
print("Models loaded successfully!")

def recognize_plate(image):
    """
    Main function for the Gradio interface.
    Takes an uploaded image, performs detection and OCR, and returns the annotated image.
    """
    if image is None:
        return None

    try:
        rgb = np.asarray(image)
        original_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        mode = "baseline" if OCR_MODEL_PATH else "multiview"
        detections = detector.read(original_bgr, ocr, mode)
        return annotate(rgb, detections, (255, 0, 0))

    except Exception as e:
        print(f"Error processing image: {e}")
        import traceback
        traceback.print_exc()
        # Return original image with error text
        error_img = image.copy() if image is not None else np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(error_img, f"Error: {str(e)[:50]}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        return error_img

def read_crop(image):
    if image is None:
        return ""
    return ocr.predict(np.asarray(image))


if __name__ == "__main__":
    with gr.Blocks(title="Indian Number Plate Recognition", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# Indian Number Plate Recognition")
        with gr.Tab("Vehicle photo"):
            photo = gr.Image(type="numpy", label="Vehicle photo")
            detect = gr.Button("Detect and read plate")
            annotated = gr.Image(type="numpy", label="Detected plates")
            detect.click(recognize_plate, photo, annotated, api_name="predict")
        with gr.Tab("Plate crop"):
            crop = gr.Image(type="numpy", label="Cropped plate")
            read = gr.Button("Read plate")
            text = gr.Textbox(label="Recognized plate text")
            read.click(read_crop, crop, text, api_name="read_crop")
    demo.launch()
