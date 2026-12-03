# AUDIOX AI – Intelligent Speech Enhancement System

## Overview

AUDIOX AI is a deep-learning-based speech enhancement system designed to improve the intelligibility and quality of noisy speech recordings.

The system uses a pretrained FRCRN_SE_16K model through the ClearVoice framework to suppress background noise and produce enhanced speech audio.

## Objectives

- Accept noisy speech recordings.
- Apply deep-learning-based speech enhancement.
- Generate enhanced WAV audio.
- Compare noisy and enhanced recordings.
- Visualize audio waveforms and spectrograms.
- Provide an interactive Streamlit dashboard.
- Support batch audio processing.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Enhancement Framework | ClearVoice |
| Model | FRCRN_SE_16K |
| Frontend | Streamlit |
| Audio Processing | SoundFile, NumPy |
| Visualization | Matplotlib |
| Development | Google Colab |
| Version Control | GitHub |

## Project Structure

- `notebooks/` – Model experimentation and testing.
- `src/` – Reusable audio processing modules.
- `app/` – Streamlit frontend.
- `assets/` – Application assets.
- `uploads/` – Temporary input audio.
- `outputs/` – Enhanced audio results.

## Current Scope

The current implementation focuses on speech enhancement. It is not a universal audio source separation system.

## Development Status

Under development.
