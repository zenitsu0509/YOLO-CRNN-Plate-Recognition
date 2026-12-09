# Gradio demo videos

- **Road car** uses the 193-frame daylight clip as distributed in [vipulcj’s Indian plate recognition repository](https://github.com/vipulcj/AUTOMATIC-LICENSE-PLATE-RECOGNITION-FOR-INDIAN-VEHICLES-/blob/1ec0e751a3d3ce1e4b81f3d809e7c97089c7b834/input.mp4). The source repository’s [Apache 2.0 license](LICENSE.txt) is included with these files.
- **Webcam replay** is the original 33-frame WebM captured during the Gradio webcam test. A simulated camera replayed a resized, looping excerpt of the same road footage. It includes the recording boundary and is an example of camera input. Both demos run the selected models on the source pixels.

The road demo produces one ID for the foreground plate across all 193 frames. In the short webcam replay, the correct reading wins over 29 frames, then a second ID gives an incorrect reading over three frames near the recording boundary.
