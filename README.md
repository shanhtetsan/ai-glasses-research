<div align="center">

# AI Smart Glasses for Blind and Low-Vision Walkers

**Open, programmable research glasses that warn a blind walker in time, and point the right way.**

![status](https://img.shields.io/badge/status-pilot-orange)
![python](https://img.shields.io/badge/python-3.11-blue)
![fastapi](https://img.shields.io/badge/backend-FastAPI%20on%20Fly.io-009688)
![model](https://img.shields.io/badge/model-Gemini%20Live-4285F4)
![device](https://img.shields.io/badge/device-ESP32--S3-E7352C)
![app](https://img.shields.io/badge/app-iOS%20(Swift)-black)
![license](https://img.shields.io/badge/license-MIT-green)

BMCC / CUNY undergraduate research · Advisor: Prof. Hao Tang · Mentor: Prof. Jiawei Liu<br>
Participant testing with **VISIONS / Services for the Blind and Visually Impaired**, New York City

<img src="docs/figures/glasses_exploded.png" width="85%" alt="Exploded illustration of the 3D-printed glasses: RGB camera, thermal sensor, 6-axis IMU and Wi-Fi microcontroller, powered by a USB-C power bank">

<sub><b>Figure 1.</b> What is inside the glasses. Illustration of the 3D-printed frame with each part pulled out.</sub>

</div>

---

## Updates
- **2026-12** — Human labeling of WalkVLM test frames started (Label Studio): object, danger level, what to do, with a box around each hazard. CRSP Winter oral presentation (Dec 9).
- **2026-11** — Direction test: drawing clock lines on the image raises side-hazard direction accuracy (left 4/26 → 11/26, right 14/39 → 19/39).
- **2026-11** — Independent re-evaluation of WalkStream's released generator on all 1,007 WRD test clips ([results](#walkstream-re-evaluation)).
- **2026-10** — iOS companion app: hold-to-talk, spoken replies, works with the screen off. Trial recorder: every question, frame and answer saved and replayable.
- **2026-08** — Pilot sessions with blind and low-vision participants (P01 at VISIONS, P02 at BMCC). 62-minute continuous run.

---

## Hardware

| Part | What it enables |
|---|---|
| RGB camera | Forward view of the walking path for the vision-language model |
| Thermal sensor (MLX90640, 32×24) | Detects people and hot surfaces, including in low light |
| 6-axis IMU (MPU-6050) | Tracks head direction and movement |
| Wi-Fi microcontroller (XIAO ESP32-S3) | Streams camera, thermal and motion data to the server |
| USB-C power bank | Powers the glasses through one cable |
| Phone (iOS app) | Microphone, spoken replies and vibration feedback |

|  | Box prototype | Slim prototype |
|---|---|---|
| RGB camera | ✓ | ✓ |
| Thermal sensor | ✓ | — |
| IMU | ✓ | ✓ |
| Used at VISIONS | ✓ | — |
| Power | USB-C power bank | USB-C power bank |

---

## How it works

<p align="center"><img src="docs/figures/system.svg" width="85%" alt="System overview"></p>
<p align="center"><sub><b>Figure 2.</b> System overview. Glasses and phone connect to a FastAPI backend on Fly.io, which talks to Gemini Live and saves every trial to the archive.</sub></p>

<p align="center"><img src="docs/figures/turn.svg" width="85%" alt="One question end to end"></p>
<p align="center"><sub><b>Figure 3.</b> One question, end to end: hold to talk → release → the freshest frame is pinned to the question → Gemini answers → spoken reply on the phone.</sub></p>

<!-- TODO Figure 4: what the glasses capture — camera frame, thermal frame and head direction from the same moment. -->

---

## Results so far

All numbers are from a small indoor pilot. They describe this system and these samples, not blind walkers in general.

### Which side is the hazard on?

<p align="center"><img src="docs/figures/results_direction.svg" width="90%" alt="Bar chart: with clock lines drawn on the image, left-side direction accuracy rises from 15% (4 of 26) to 42% (11 of 26) and right-side from 36% (14 of 39) to 49% (19 of 39)"></p>

We ask the AI where a side hazard is, as a clock direction. Drawing clock lines on the image almost triples accuracy on the left side. It's a real gain, but not yet good enough to guide a walk.

<details><summary>Show the numbers</summary>

Single frame per clip from the WalkVLM WRD test set. An answer is correct if it is within one clock hour of the direction in the human-written warning.

| Hazard side | n | Plain image | With clock lines |
|---|---|---|---|
| Left | 26 | 4 (15%) | 11 (42%) |
| Right | 39 | 14 (36%) | 19 (49%) |

</details>

### Re-checking a published model

<p align="center"><img src="docs/figures/results_walkstream.svg" width="90%" alt="WalkStream said 11 o'clock on all 1,007 clips; a fixed sentence scores higher on ROUGE-L (0.382 vs 0.371); its direction accuracy, 416 of 734, equals always answering 11 o'clock"></p>

WalkStream looks fine on its usual word-match score. Tested clip by clip, it gives the same direction every time. That's why we score each part of a warning on its own instead of counting matching words.

<details><summary>Show the numbers</summary>

WalkStream's released reminder generator, run with the authors' own test script on all 1,007 WRD test clips.

| | ROUGE-1 | ROUGE-L |
|---|---|---|
| WalkStream generator | 0.405 | 0.371 |
| One fixed sentence, image ignored | 0.413 | 0.382 |

- Every output (1,007 / 1,007) says "11 o'clock".
- On the 734 clips whose warning gives a direction, it is right on 416, exactly as many as always answering "11 o'clock".

</details>

### Pilot sessions with blind and low-vision participants

<p align="center"><img src="docs/figures/results_pilot.svg" width="90%" alt="About 2.2 seconds median from end of question to first spoken word; a 62-minute continuous run; most wrong answers came after the object left the camera's view"></p>

Participants also asked for steady guidance while walking, and for control over when the glasses listen.

---

## Contributions
1. **An open, programmable glasses platform** with camera, thermal and motion sensing, audio on the phone, and a trial recorder that saves every question with its frame, answer and timing so any test can be replayed.
2. **An independent re-evaluation of WalkStream** on all 1,007 WRD test clips, showing that its direction output is constant and that ROUGE does not separate it from a fixed sentence.
3. **Per-part scoring of walking warnings** (object, direction, danger, action) and a simple visual prompt, clock lines, that improves side-hazard direction on our test sample.
4. **A pilot with blind and low-vision participants**, indoors, with on-device latency measurement.

We do not propose a new model or a new dataset, and we do not claim to outperform WalkVLM.

## Limitations
- Small samples: 26 left and 39 right clips in the direction test; pilot participants indoors only.
- One frame per clip; motion over time is not used yet.
- Human labels are in progress and have not yet been checked for agreement between labelers.
- No depth sensing: distances and "the path is clear" statements are not verified.

## Privacy
Participant testing runs under the project's IRB agreements. Faces in published images are blurred. Trial data is stored in project storage and is not released.

---

## Getting started
Developer setup, the repository layout, environment variables and the API list are in [`docs/DEVELOPER.md`](docs/DEVELOPER.md). New team members start with [`ONBOARDING.md`](ONBOARDING.md) and [`PROJECT_CONTEXT.md`](PROJECT_CONTEXT.md).

## Team
| Role | People |
|---|---|
| Advisor | Prof. Hao Tang |
| Research mentor | Prof. Jiawei Liu |
| Student lead | Shan Htet San |
| Contributors | Ian, Md, Phone, Evis, Austin, Kirk, Anthony |

## Acknowledgements
Supported by the CUNY Research Scholars Program (CRSP) at BMCC. Thanks to the participants and staff at VISIONS. We build on WalkVLM (Yuan et al., ICCV 2025) and its released data.

## Citation
```bibtex
@misc{htetsan2026aiglasses,
  title  = {AI Smart Glasses for Blind and Low-Vision Walkers},
  author = {Htet San, Shan and others},
  year   = {2026},
  howpublished = {\url{https://github.com/shanhtetsan/ai-glasses-research}}
}
```
