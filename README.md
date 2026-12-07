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

<p align="center"><img src="docs/figures/results_direction.svg" width="75%" alt="Grouped bar chart: direction accuracy for left hazards rises from 4/26 to 11/26 with clock lines, and for right hazards from 14/39 to 19/39"></p>
<p align="center"><sub><b>Figure 4.</b> Side-hazard direction accuracy with a plain image vs. the same image with clock lines drawn on. One frame per clip; correct = within ±1 clock hour of the human warning. Error bars: 95% Wilson intervals.</sub></p>

Clock lines help on both sides, most on the left (15% → 42%). The intervals are wide at this sample size, so this is a promising cue, not a solved problem.

<details><summary>Show the numbers</summary>

Single frame per clip from the WalkVLM WRD test set. An answer is correct if it is within one clock hour of the direction in the human-written warning.

| Hazard side | n | Plain image | With clock lines |
|---|---|---|---|
| Left | 26 | 4 (15%) | 11 (42%) |
| Right | 39 | 14 (36%) | 19 (49%) |

</details>

### Re-checking a published model

<p align="center"><img src="docs/figures/results_walkstream.svg" width="90%" alt="Two panels: (a) a fixed sentence scores slightly higher than WalkStream on ROUGE-1 and ROUGE-L; (b) WalkStream's direction accuracy, 416 of 734, equals always answering 11 o'clock"></p>
<p align="center"><sub><b>Figure 5.</b> WalkStream's released generator on all 1,007 WRD test clips, run with the authors' own script. (a) A single fixed sentence that ignores the image scores slightly higher on ROUGE. (b) Every output says "11 o'clock"; on the 734 clips whose warning gives a direction, its accuracy equals always answering "11 o'clock". Error bars: 95% Wilson intervals.</sub></p>

Word-overlap scores cannot tell this model from a constant answer, so we score each part of a warning (object, direction, danger, action) on its own.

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

- Median time from the end of the user's question to the first spoken audio: **≈ 2.2 s**, measured on the device.
- Most wrong answers happened when the object had left the camera's view.
- Participants asked for steady guidance while walking and for control over when the glasses listen.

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
