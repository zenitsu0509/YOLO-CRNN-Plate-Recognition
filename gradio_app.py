import csv
import os
import subprocess
import tempfile
from pathlib import Path

import cv2
import gradio as gr
import imageio_ffmpeg
import numpy as np

from scripts.indian_ocr import OCRModel
from scripts.plate_detection import PlateDetector, annotate
from scripts.plate_reader import PlateReader
from scripts.track_plates import track_video

ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT / "images" / "indian"
PHOTOS = ["img_0005.jpg", "img_0022.jpg", "img_0023.jpg"]
CROPS = ["img_0005_0.jpg", "img_0022_0.jpg", "img_0023_1.jpg"]
PHOTO_CREDIT = ("Examples from [WitVix Indian Truck License Plates, v3]"
                "(https://www.kaggle.com/datasets/witvixsystem/indian-truck-license-plates-sample) "
                "· [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)")
ROAD_VIDEO = ("https://raw.githubusercontent.com/vipulcj/"
              "AUTOMATIC-LICENSE-PLATE-RECOGNITION-FOR-INDIAN-VEHICLES-/"
              "1ec0e751a3d3ce1e4b81f3d809e7c97089c7b834/input.mp4")

override = os.environ.get("PLATE_OCR_CHECKPOINT")
detector = PlateDetector(str(ROOT / "models/yolov8_3e.pt"))
ocr = OCRModel(override) if override else PlateReader(str(ROOT / "models/best_plate_ocr_model.pth"))
detector_mode = "baseline" if override else "multiview"


def recognize_plate(image):
    if image is None:
        return None
    rgb = np.asarray(image)
    detections = detector.read(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), ocr, detector_mode)
    return annotate(rgb, detections, (255, 0, 0))


def read_crop(image):
    return "" if image is None else ocr.predict(np.asarray(image))


def build_demo():
    with gr.Blocks(title="Indian Number Plate Recognition", theme=gr.themes.Soft(),
                   delete_cache=(3600, 86400)) as demo:
        gr.Markdown("# Indian Number Plate Recognition")
        with gr.Tab("Vehicle photo"):
            with gr.Row():
                photo = gr.Image(type="numpy", label="Vehicle photo", height=340)
                annotated = gr.Image(type="numpy", label="Detected plates", interactive=False, height=340)
            detect = gr.Button("Detect and read plate", variant="primary")
            gr.Examples([[str(EXAMPLES / name)] for name in PHOTOS], inputs=photo,
                        label="Indian vehicle examples", cache_examples=False)
            gr.Markdown(PHOTO_CREDIT)
            detect.click(recognize_plate, photo, annotated, api_name="predict", concurrency_id="models")
        with gr.Tab("Video tracking"):
            gr.Markdown("Upload a clip, record with your webcam, or load the road example. "
                        "Select **Track plates** after the clip is ready.")
            with gr.Row():
                video = gr.Video(label="Input clip", sources=["upload", "webcam"], interactive=True,
                                 webcam_options=gr.WebcamOptions(mirror=False, constraints={"audio": False}),
                                 height=320)
                playback = gr.Video(label="Tracked plates", interactive=False,
                                    show_download_button=True, height=320)
            with gr.Row():
                sample = gr.Button("Load road example")
                track = gr.Button("Track plates", variant="primary")
            summary = gr.Markdown()
            readings = gr.Dataframe(headers=["Track ID", "Voted plate", "Frames observed", "First frame", "Last frame"],
                                    datatype=["number", "str", "number", "number", "number"],
                                    row_count=(0, "dynamic"), interactive=False, label="Readings by track")
            download = gr.File(label="Download track CSV", interactive=False)

            def load_sample():
                local = ROOT / "results" / "demo" / "road.mp4"
                try:
                    return video.move_resource_to_block_cache(str(local) if local.is_file() else ROAD_VIDEO)
                except (OSError, ValueError) as exc:
                    raise gr.Error("Could not load the road example. Upload a clip or record with the webcam.") from exc

            def process_clip(source, progress=gr.Progress()):
                if not source:
                    raise gr.Error("Upload, record, or load a video first.")

                def update(frame, total):
                    fraction = min(0.93, 0.93 * frame / total) if total > 0 else None
                    progress(fraction, desc=f"Tracking frame {frame}")

                with tempfile.TemporaryDirectory() as directory:
                    output = Path(directory) / "run"
                    progress(0, desc="Starting plate tracking")
                    try:
                        metrics = track_video(Path(source), output, 1, detector, ocr,
                                              mode=detector_mode, on_progress=update)
                    except (OSError, ValueError, cv2.error) as exc:
                        raise gr.Error("Could not process this clip. Try a playable MP4 or a new recording.") from exc
                    progress(0.95, desc="Preparing video playback")
                    mp4 = Path(directory) / "tracked-plates.mp4"
                    subprocess.run([
                        imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error",
                        "-i", str(output / "annotated.mp4"), "-an", "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4),
                    ], check=True)
                    csv_path = output / "tracks.csv"
                    with csv_path.open(newline="") as stream:
                        rows = [[int(r["track_id"]), r["voted_text"], int(r["observations"]),
                                 int(r["first_frame"]), int(r["last_frame"])] for r in csv.DictReader(stream)]
                    count = metrics["track_count"]
                    message = f"{count} plate track{'s' if count != 1 else ''} found in {metrics['processed_frames']} frames."
                    return (playback.move_resource_to_block_cache(mp4), message, rows,
                            download.move_resource_to_block_cache(csv_path))

            sample.click(load_sample, None, video, api_name="load_road_example")
            track.click(process_clip, video, [playback, summary, readings, download],
                        api_name="track_video", concurrency_id="models")
        with gr.Tab("Plate crop"):
            with gr.Row():
                crop = gr.Image(type="numpy", label="Cropped plate", height=230)
                text = gr.Textbox(label="Recognized plate text", interactive=False)
            read = gr.Button("Read plate", variant="primary")
            gr.Examples([[str(EXAMPLES / name)] for name in CROPS], inputs=crop,
                        label="Indian plate examples", cache_examples=False)
            gr.Markdown(PHOTO_CREDIT)
            read.click(read_crop, crop, text, api_name="read_crop", concurrency_id="models")
    return demo


if __name__ == "__main__":
    build_demo().queue().launch()
