# AUDIOX AI – Intelligent Speech Enhancement System

AUDIOX AI is a deep-learning-based speech enhancement system designed to improve the clarity of noisy speech recordings.

[![LIVE DEMO](https://img.shields.io/badge/🚀_LIVE_DEMO-FF0000?style=for-the-badge&logo=streamlit&logoColor=white)](https://audioxai.streamlit.app/)

## Features

- Upload noisy WAV audio files.
- Enhance speech using a pretrained deep learning model.
- Listen to the original and enhanced audio.
- Download the enhanced WAV output.
- Simple interactive Streamlit dashboard.

## Technology Stack

- Python
- PyTorch
- ClearVoice
- FRCRN_SE_16K
- Streamlit
- NumPy
- SoundFile

## Model

AUDIOX AI uses the pretrained **FRCRN_SE_16K** model through the ClearVoice framework for speech enhancement.

## Project Structure

```text
AUDIOX_AI/
├── app/
│   └── app.py                  # Updated Streamlit UI (waveforms, spectrograms, session state)
├── src/
│   ├── __init__.py             # Optional package marker
│   ├── audio_processor.py      # Existing ClearVoice speech enhancement logic
│   └── visualizer.py           # New waveform & spectrogram rendering module
├── requirements.txt            # Add matplotlib, numpy, soundfile
└── README.md
```

## Installation

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

From the project root directory:

```bash
streamlit run app/app.py
```

## Input

- WAV audio files containing noisy speech.

## Output

- Enhanced WAV audio files.

## Project Scope

Academic project focused on deep-learning-based speech enhancement using a pretrained model.

---

**AUDIOX AI – Intelligent Speech Enhancement System**
