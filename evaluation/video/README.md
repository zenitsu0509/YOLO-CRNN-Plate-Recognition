# Indian plate tracking pilot

Two real clips provide a small check of plate localization, identity continuity, and exact transcription. We manually boxed the foreground registration markings on selected source frames and followed the same vehicle across keyframes. We verified each box against decoded frames. Readability was judged from the source footage. The CSVs store SHA-256 digests of complete uppercase alphanumeric reference strings. A blank digest indicates an uncertain transcription, which still counts toward localization. Distant vehicles outside these annotations are unscored.

| Local filename | Source | SHA-256 |
| --- | --- | --- |
| road.mp4 | [Daylight mountain road, 1920 × 1080](https://github.com/vipulcj/AUTOMATIC-LICENSE-PLATE-RECOGNITION-FOR-INDIAN-VEHICLES-/blob/1ec0e751a3d3ce1e4b81f3d809e7c97089c7b834/input.mp4) | `025dd7100a387e5cc89eef599c325b8ead737f88ece662dc5cdbf16d3b1770c7` |
| rain.mp4 | [Rainy traffic camera, 640 × 360](https://github.com/ka0913560-hub/ANPR-Traffic-Intelligence/blob/c2548346c54dcf69bb7674feb9add144e1afd533/ANPR-Traffic-Intelligence-main/videos/cam_2.mp4) | `0703c7673a0822dfc3cbe5465dca62a268cf55b5852c5d89739b2d54538cd690` |
| bengaluru.webm | [Ramana Maharshi Road, Bangalore (2025) 01, by Gpkp, CC BY-SA 4.0](https://commons.wikimedia.org/wiki/File:Ramana_Maharshi_Road,_Bangalore_(2025)_01.webm) | `796bcf9e9b6ede9427ea9af306fe7d908ee4a31c89c5efef63a24b5cfb12b18c` |

Use the bundled road clip and download the rain and night clips from their source pages. From the repository root run

```bash
python -m scripts.track_plates examples/video/road.mp4 --output results/road
python -m scripts.evaluate_plate_tracks evaluation/video/road.csv results/road
python -m scripts.track_plates rain.mp4 --output results/rain
python -m scripts.evaluate_plate_tracks evaluation/video/rain.csv results/rain
python -m scripts.track_plates bengaluru.webm --stride 6 --output results/night
```

Each labeled keyframe uses one-to-one box matching at IoU ≥ 0.50. A missed track has no matching box on any labeled keyframe. An observed ID switch occurs when a reference’s next matched keyframe has a different predicted ID, including after a gap. For OCR we assign predicted IDs to reference IDs one-to-one, maximizing assigned pairs and then the number of matched boxes. The first-read and voted-read measures both use all readable references as their denominator, including any missed by the detector. Sparse labels support a pilot comparison. They do not cover every vehicle or every frame.

## Pilot results

| Clip and processing stride | Labeled tracks found | Matched keyframe boxes | Observed ID switches | First read exact | Voted read exact | Processed FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Daylight road, every frame | 1/1 | 7/7 | 0 | 1/1 | 1/1 | 7.4 |
| Rain camera, every frame | 0/5 | 0/20 | — | 0/2 | 0/2 | 11.9 |
| Same daylight road, every fifth frame | 1/1 | 6/7 | 2 | 1/1 | 1/1 | 7.4 |

On the two distinct labeled clips, voting and the first reading each scored 1/3 across readable tracks. The road run maintained the same ID for the foreground car across all 193 frames. The initial implementation also produced two IDs for the words KERALA and KASHMIR on the rear window. Both were weak detector proposals that two OCR readers transcribed identically. The current multiview pipeline requires a digit in any nonempty transcription. This removed both false tracks. The repeat run returned only the labeled car, with the correct voted reading across 193 observations. On the rainy clip, the detector proposed boxes at IoU ≥ 0.50 for 10 of 20 labeled observations, but every matching proposal failed the pipeline’s acceptance rules. ByteTrack therefore had no accepted plate to start a track. With zero matches on that clip, ID continuity could not be assessed.

On the separate Bengaluru night video the tracker returned zero IDs across 204 processed frames (one in six), at 15.0 processed FPS. This is a glare and distance stress test without transcription ground truth. The timings measure decoding, inference, tracking and annotated video writing on a local CPU after model initialization. They vary with hardware and system load. [Aggregate results for these runs](../results.json) · [Photo and crop benchmarks](../../BENCHMARKS.md)

## Small yellow plate recovery

The default detector missed every labeled track on the rainy 640 × 360 recording. We audited each annotated frame before ByteTrack. At IoU ≥ 0.50 the detector proposed 10 of 20 labeled boxes. All 10 failed the per-frame visual and OCR acceptance checks. Two rickshaws had no matching proposals at all. For example, at frame 5 the bus had a proposal at IoU 0.84 and detector confidence 0.023.

The optional recovery mode adds vertically enlarged and mirrored views using the same CCPD weights. Repeated, overlapping yellow candidates can start a track even when a single frame has weak evidence. OCR still reads the original pixels. The settings were developed using this rainy footage. [Implementation details](../../ARCHITECTURE.md#tracking-and-exports)

| Rainy reference | Labeled boxes | Original proposals | Recovery proposals | Accepted on single-frame evidence in recovery | Matched by final tracker |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bus | 3 | 2 | 3 | 1 | 2 |
| Rickshaw 1 | 3 | 3 | 3 | 3 | 3 |
| Rickshaw 2 | 2 | 0 | 2 | 0 | 2 |
| Rickshaw 3 | 8 | 5 | 8 | 3 | 7 |
| Rickshaw 4 | 4 | 0 | 0 | 0 | 0 |
| **Total** | **20** | **10** | **16** | **7** | **14** |

We processed every frame in each clip with both configurations, matching predictions to the original labels. A track counts as found when it matches at least one labeled keyframe. Voted OCR is exact only if the entire registration matches the readable reference assigned to that ID.

| Clip and mode | Tracks found | Keyframe boxes matched | Voted OCR exact | Total predicted IDs | IDs without a labeled match | Processed FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rain, default | 0/5 | 0/20 | 0/2 | 0 | 0 | 11.9 |
| Rain, recovery | **4/5** | **14/20** | **1/2** | 8 | 4 | 4.6 |
| Daylight, default | 1/1 | 7/7 | 1/1 | 1 | 0 | 7.4 |
| Daylight, recovery | 1/1 | 7/7 | 1/1 | 1 | 0 | 4.2 |

Recovery found the bus and three rickshaws without an observed ID switch on matched keyframes. The third rickshaw’s voted registration was correct. The bus reading was incomplete. The fourth rickshaw’s labeled box was 46–56 pixels wide and 18–21 pixels high. Even with the extra views, YOLO produced no matching box on its four labeled frames. Four predicted IDs never matched an annotation, and two predicted boxes were unmatched on annotated frames. The sparse annotations cannot establish whether all four IDs were false positives. The daylight car kept a single ID for 193 frames. [Machine-readable results](../results.json)

Run the audit and repeat the paired test from the repository root. Each tracker command requires a new output directory. Set `RAIN` to the downloaded clip listed above.

```bash
RAIN=/path/to/rain.mp4
python -m scripts.audit_video_proposals "$RAIN" evaluation/video/rain.csv
python -m scripts.audit_video_proposals "$RAIN" evaluation/video/rain.csv --small-yellow-plates

for name in rain road; do
  clip="$RAIN"
  if [ "$name" = road ]; then clip=examples/video/road.mp4; fi
  python -m scripts.track_plates "$clip" --output "results/${name}-default"
  python -m scripts.track_plates "$clip" --small-yellow-plates --output "results/${name}-recovery"
  python -m scripts.evaluate_plate_tracks "evaluation/video/${name}.csv" "results/${name}-default"
  python -m scripts.evaluate_plate_tracks "evaluation/video/${name}.csv" "results/${name}-recovery"
done
```
