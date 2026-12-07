<div align="center">

# AI Smart Glasses for Blind and Low-Vision Navigation

**Ask a question out loud. Get a spoken answer about what's actually in front of you.**

Wearable camera glasses + a cloud backend + Gemini Live, built and field-tested by an undergraduate research team at BMCC (CUNY).

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](#-quick-start)
[![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)](#-how-it-works)
[![ESP32-S3](https://img.shields.io/badge/ESP32--S3-firmware-E7352C?logo=espressif&logoColor=white)](#-hardware)
[![Gemini Live](https://img.shields.io/badge/Gemini_Live-multimodal-8E75B2?logo=googlegemini&logoColor=white)](#-how-it-works)
[![Fly.io](https://img.shields.io/badge/deployed_on-Fly.io-7B3BE2)](#-quick-start)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](./LICENSE)

[How it works](#-how-it-works) • [What we found](#-what-we-found) • [Research tooling](#-research-tooling) • [Quick start](#-quick-start) • [Hardware](#-hardware) • [Team](#-team)

</div>

<div align="center">
  <img src="docs/figures/glasses_exploded.png" alt="Exploded view of the 3D-printed glasses: thermal sensor, RGB camera, 6-axis IMU and Wi-Fi microcontroller on the frame, powered by a USB-C power bank" width="90%">
</div>

> [!IMPORTANT]
> This is a **research prototype**, not an assistive product. It is tested indoors, under supervision, with a researcher present. Do not rely on it for unsupervised navigation.

---

## 🔥 Latest updates

| When | Milestone |
|---|---|
| 🆕 2026.11 | **Field test from a browser.** Open `/test` in Safari and the phone's camera, mic and compass run a full trial. Nothing to install. Push-to-talk now ends each turn explicitly, so replies arrive every time. |
| 🗺️ 2026.11 | **Landmark maps.** Stand at a spot, point the phone, name a landmark. The map (with compass bearings) can be sent with each question as an experimental condition. |
| 🧪 2026.10 | **Trial archive.** Every turn, the exact frame the model saw, and the settings in force are recorded, auto-scored by a Gemini judge, and backed up to R2. Conditions (like frame pinning on/off) are set per trial, so both arms of an experiment run on one deploy. |
| 📌 2026.10 | **Pin a fresh frame to every question.** Our fix for stale answers (see below). |
| 👥 2026.08 | **First two pilot sessions** with blind and low-vision participants (VISIONS, NYC and BMCC). 72 logged cases grouped into 15 recurring failure patterns. |
| 🔊 2026.07 | **Full voice loop on real hardware:** mic → model → speaker, with camera and thermal streaming over one shared WebSocket. |
| 🌱 2026.06 | **Forked** from [OpenAIglasses_for_Navigation](https://github.com/AI-FanGe/OpenAIglasses_for_Navigation) and rebuilt for English, the cloud, and Gemini Live. |

## ✅ Status at a glance

| Part | Status | Where |
|---|---|---|
| **Glasses firmware** (camera, thermal, IMU) | Working | [`compile/compile.ino`](./compile/compile.ino) |
| **Cloud backend** (Gemini Live, turn handling) | Deployed on Fly.io | [`app_main.py`](./app_main.py) |
| **Browser field-test page** | Working | `/test` · [`static/field_test.js`](./static/field_test.js) |
| **Trial recorder, scorer, viewer** | Working | [`trial_recorder.py`](./trial_recorder.py) · [`trial_scorer.py`](./trial_scorer.py) · `/trials` |
| **Landmark maps** | Experimental condition | [`landmark_graph.py`](./landmark_graph.py) |
| **Depth / obstacle sensing** | ❌ Not built. Guidance is not backed by depth. | — |
| **Outdoor navigation** (crosswalks, traffic lights) | ❌ Inherited from upstream, not tested by us | `workflow_*.py` |

---

## 🚀 Introduction

People who are blind or have low vision often need a quick answer to a simple question: *what's in front of me? which way is the door? what does this sign say?* Multimodal models like Gemini can answer these from a camera image. Putting one on a person's face, though, raises problems a demo never shows:

- **Stale answers.** A streaming model can confidently describe a frame from many seconds ago. In one pilot session it described *the floor for 27 seconds* while the camera faced a wall.
- **Unreliable turns.** Without a clear "I'm done talking" signal, the model waits for silence that never comes and only sometimes replies.
- **No way to check.** If you can't see which frame the model saw, you can't tell a vision mistake from a timing mistake.

✨ **What this project contributes:**

1. **A working end-to-end system:** ESP32-S3 glasses streaming camera and thermal to a cloud backend, with spoken questions and answers through a phone.
2. **Frame pinning:** each question is grounded in the newest camera frame, and only if it is under 3 seconds old. It's a per-trial switch, so it can be tested as an A/B condition.
3. **Research infrastructure:** a trial recorder, an automatic scorer and a viewer that show, for every answer, the exact frame and settings the model was given.
4. **Honest pilot findings** from sessions with blind and low-vision participants (below).

---

## 🛰️ How it works

<div align="center">
  <img src="docs/figures/system.svg" alt="System diagram: glasses and phone stream to a FastAPI backend on Fly.io, which talks to Gemini Live and writes a trial archive" width="90%">
  <div style="width:90%; text-align:justify; margin-top:6px;">
    <b>Fig. 1 —</b> System overview. The glasses send camera and thermal frames over a single WebSocket. Speech and spoken replies go through the phone. The backend rotates every frame once at ingest, attaches a fresh frame to each question, forwards it to Gemini Live, and records everything for later analysis.
  </div>
</div>

<br>

<div align="center">
  <img src="docs/figures/turn.svg" alt="One question end to end: hold to talk, release, pin a frame, Gemini answers, spoken reply" width="90%">
  <div style="width:90%; text-align:justify; margin-top:6px;">
    <b>Fig. 2 —</b> One question, end to end. Releasing the button ends the turn explicitly, the newest frame is pinned to it, and the reply streams back as audio. Our main latency metric runs from the end of speech to the first audio of the reply.
  </div>
</div>

---

## 📊 What we found

From two pilot sessions (P01, P02) with blind and low-vision participants. This is a **feasibility pilot with a small n**, so these are observations, not population claims.

| Finding | What it means |
|---|---|
| 🕰️ **Stale grounding is the core failure** | The model attended to old frames buried in a long session. It's a *context* problem, not a network problem, which is why we now pin a fresh frame to every question. |
| 📉 **Better metrics ≠ better experience** | Between sessions, latency and frame rate improved, and the participant's experience got *worse*. We now track system metrics and user outcomes separately. |
| 🔁 **Most "interruptions" weren't real** | 163 of 251 turns logged as "user interrupted" came from a firmware race in how turns ended. |
| 🎙️ **Participants wanted to choose when it listens** | Both participants, unprompted, asked for wake-word activation after the always-on mic picked up nearby conversation. The phone and `/test` page now use push-to-talk. |
| ⚠️ **Guidance without depth is a safety gap** | The system could suggest movement with no obstacle or depth check. We flag this rather than ship guidance we can't back up. |

Full reasoning, decisions and dead ends: [`PROJECT_CONTEXT.md`](./PROJECT_CONTEXT.md).

---

## 🔬 Research tooling

| Tool | What it does |
|---|---|
| **`/test` field-test page** | A tester opens a link in Safari. The phone becomes the camera, mic, speaker and compass, using the same wire protocol as the glasses and the iOS app. |
| **Trial recorder** | Logs every question, answer, frame sent to the model, and the config actually in force (not what was requested), so a mislabelled condition gets caught. |
| **Auto-scorer** | Groups each question with its answer window and scores it with a Gemini judge. Distances are checked by a deterministic rule, never by the judge. |
| **`/trials` viewer** | Step through a trial turn by turn and see the frame the model saw for each answer. |
| **Per-trial conditions** | Switch frame pinning or landmark maps on or off per trial. Both arms run on the same build and the same machine. |

---

## ⚡ Quick start

```bash
git clone https://github.com/shanhtetsan/ai-glasses-research.git
cd ai-glasses-research

python -m venv venv && source venv/bin/activate
pip install -r requirements-cloud.txt      # the production stack (no torch)

echo "GEMINI_API_KEY=your-key" > .env
python3 app_main.py                        # dashboard on http://localhost:8081
```

> [!NOTE]
> `requirements.txt` is the older local workstation stack (torch, YOLO, local Whisper). It is **not** what runs in production. Env vars, endpoints and deploy steps are in the [developer guide](./docs/DEVELOPER_GUIDE.md).

**Firmware:** open [`compile/compile.ino`](./compile/compile.ino) in the Arduino IDE with the XIAO ESP32-S3 board package, set your own WiFi and server host, and flash. The patched WebSocket library is vendored in the sketch folder.

**Tests:** `PYTHONPATH=. venv/bin/python tests/<file>.py`

---

## 🔧 Hardware

| Part | Model | Role |
|---|---|---|
| Microcontroller | Seeed XIAO ESP32-S3 Sense | WiFi, 8 MB PSRAM |
| Camera | OV2640 | Scene capture |
| Thermal | MLX90640 (32×24) | Heat map of the scene |
| IMU | MPU-6050 (I2C) | Head motion and orientation |
| Audio | Phone (iOS app or Safari) | Push-to-talk mic and spoken replies |

Power comes from a USB-C power bank. The frame is 3D-printed.

---

## 📂 Code structure

```text
.
├── compile/                  # ESP32-S3 firmware (camera, thermal, IMU) + vendored WebSocket fork
├── app_main.py               # FastAPI backend: WebSockets, Gemini Live, turn handling
├── gemini_live_client.py     # Gemini Live session, rotation and resumption
├── perception_orientation.py # One-time frame rotation at ingest
├── trial_recorder.py         # Records every turn, frame and config
├── trial_scorer.py           # Gemini-judge scoring per question window
├── trial_storage.py          # R2 backup
├── landmark_graph.py         # Landmark maps (experimental condition)
├── phone_capture.py          # Imports the phone's own copy of a trial
├── static/ · templates/      # Dashboard, /test field-test page, /trials viewer
├── tests/                    # Test suite (plain Python, no pytest)
└── docs/                     # Developer guide, figures, devlog template
```

---

## 👥 Team

**BMCC (CUNY) undergraduate research** · Advisor: **Prof. Hao Tang** · Research mentor: **Prof. Jiawei Liu**
Participant testing in partnership with **VISIONS / Services for the Blind and Visually Impaired**, New York City.

| | |
|---|---|
| **Project lead** | Shan Htet San |
| **Contributors** | Ian, Md, Phone |

Development log: [`DEVLOG.md`](./DEVLOG.md) · Team tasks: [`TEAM_OPS.md`](./TEAM_OPS.md) · New contributors: [`ONBOARDING.md`](./ONBOARDING.md)

## 🙏 Acknowledgements

This project began as a fork of [**OpenAIglasses_for_Navigation**](https://github.com/AI-FanGe/OpenAIglasses_for_Navigation) by AI-FanGe (MIT). We replaced its Chinese voice stack and local Qwen pipeline with Gemini Live in the cloud, and added the phone audio path, frame pinning and the trial tooling. Some upstream modules (blind-path, crosswalk and traffic-light workflows) are still in the repo but are not part of what we deploy or test.

Related work that shaped our thinking: [WalkVLM](https://github.com/xiaoyuan1996/walkvlm), UNav, AnyLoc, OpenEQA.

## 📄 License

[MIT](./LICENSE). Upstream copyright is retained.
