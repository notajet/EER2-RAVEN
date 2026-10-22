# EER.2-RAVEN

Python repository for an edge-based cognitive RF monitoring system built around the Deepwave AIR7201-B.

RAVEN is being developed as part of Project EER.2 under the Future Research Careers Scheme. The system uses the AIR7201-B software-defined radio platform to capture I/Q samples, calculate FFT/PSD outputs, generate live spectrograms, perform stepped-frequency scanning, and support AI-based RF signal detection and classification.

## Current Capabilities

- Live I/Q capture using the AIR7201-B and SoapySDR
- FFT and PSD analysis examples
- Live RF spectrum display
- Live scrolling spectrogram display
- PyQt5-based RAVEN dashboard interface
- Hosted AI inference integration for RF signal detection
- Wi-Fi and Bluetooth-style signal detection testing
- Detection overlay with class, confidence, centre frequency, and bandwidth
- Wideband stepped-frequency scan window
- Stitched wideband spectrogram generation
- Output saving for captured scan segments and stitched results
- Device diagnostics display placeholders

## Study Checklist

[Download the RAVEN Study Checklist](docs/RAVEN_Study_Checklist.html)
and open it in a browser. It includes readings, exercises and self-test
questions covering RF sampling, signal processing, AI and edge inference.
Checkbox progress and notes are saved in the browser.

## Repository Structure

```text
EER2-RAVEN/
├── examples/        # Standalone test and learning scripts
├── raven/           # Main RAVEN dashboard application
├── docs/            # Project documentation and reports
├── dataset/         # Captured/labelled data where applicable
├── pre-existing/    # Deepwave/platform material kept for reference
└── README.md
