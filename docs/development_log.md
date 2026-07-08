## 25 June 2026 — Repository and Receiver Examples

### Completed Work

- Created and organised the main `EER2-RAVEN` repository.
- Confirmed that the AIR7201-B could be accessed remotely through SSH.
- Began separating standalone example scripts from the main RAVEN application code.
- Created early receiver and recording examples to test the AIR7201-B receive path independently.
- Confirmed that live I/Q samples could be acquired from the device and plotted remotely using XQuartz.
- Selected the initial software stack for development, including Python, SoapySDR, NumPy, Matplotlib, PyQt5, and later TensorRT for edge inference.

### Current Objective

Build a reliable set of standalone examples before integrating each feature into the main RAVEN dashboard application.

### Notes

The standalone examples are intended to act as smaller test programs for individual functions such as receiving samples, recording I/Q data, calculating PSD, and displaying spectrum plots. This reduces the risk of adding untested functionality directly into the dashboard.


## 26 June 2026 — PSD and Spectrogram Testing

### Completed Work

- Continued testing the AIR7201-B receive path using Python and SoapySDR.
- Developed the initial PSD calculation example.
- Added absolute frequency-axis calculation so received spectrum data could be displayed in MHz rather than only FFT bins.
- Began testing spectrogram and spectrograph-style visualisation from repeated PSD frames.
- Started a project development log to record progress, problems, and design decisions.
- Continued organising the repository structure to separate documentation, examples, application code, and pre-existing Deepwave material.

### Current Objective

Develop the signal-processing foundation needed for the live RAVEN dashboard.

### Technical Notes

The PSD display forms the basis for the main live RF spectrum. Each received I/Q sample block is converted into a frequency-domain representation using an FFT, with the resulting power values displayed against the receiver centre frequency and sample-rate-derived frequency axis.


## 27 June 2026 — System Architecture and Documentation

### Completed Work

- Started documenting the RAVEN system architecture.
- Added further detail to the project planning document.
- Began drafting the common problems and solutions section for future users.
- Documented the current example development progress.
- Continued early device diagnostics testing, including checking available system information and Jetson diagnostic tools.
- Planned the remaining major project documents, including the project plan, setup guide, RF detector development document, AIR7201-B overview, troubleshooting guide, and dashboard design documents.

### Current Objective

Create enough supporting documentation so that the project can be maintained and continued by another student or researcher.

### Notes

Documentation is being developed alongside the application so that setup steps, dependency issues, and hardware-specific problems are recorded while they are still current.


## 28 June 2026 — Dashboard Structure and Git Workflow

### Completed Work

- Changed the Git workflow on the AIR7201-B from HTTPS/token use to SSH key access for easier repository updates.
- Continued testing live spectrum analysis tools.
- Added live spectrum plotting into the developing dashboard structure.
- Improved the GUI layout and began shaping the dashboard around the expected final interface.
- Continued refining the system architecture and planning the final documentation set.

### Current Objective

Move from standalone plotting examples toward a functional integrated dashboard.

### Notes

The dashboard is still being developed carefully around smaller tested features. The immediate priority is to keep the receiver, plotting, and interface controls reliable before adding more complex features.


## 1 July 2026 — Live Spectrogram and Inference Pipeline Foundation

### Completed Work

- Added a live spectrogram display beneath the RF spectrum plot.
- Began developing the inference pipeline required for RF signal classification.
- Investigated whether suitable pre-existing RF datasets were available.
- Continued improving the GUI structure and layout.
- Started planning how spectrogram captures could be converted into images suitable for model training and inference.

### Current Objective

Prepare the dashboard for AI-assisted signal detection by generating a suitable spectrogram representation from live RF data.

### Technical Notes

The spectrogram is created by stacking recent PSD frames over time. This provides a useful visual representation for signals that change over time, including bursty Wi-Fi activity and narrowband hopping behaviour.


## 2 July 2026 — Centre Frequency Control and Antenna Testing

### Completed Work

- Worked on the functional overview document for the RAVEN application.
- Improved centre-frequency control in the dashboard.
- Confirmed that the dashboard could display the full selected bandwidth around the chosen centre frequency.
- Prepared the system for testing with an antenna.
- Obtained a Wi-Fi/Bluetooth antenna and confirmed it could be used for initial 2.4 GHz testing.

### Current Objective

Move from receiver-only testing toward real RF signal observation using an antenna.

### Notes

The ability to change centre frequency from the dashboard is important because it allows the same interface to be used for live inspection, dataset collection, and later stepped-frequency scanning.


## 3 July 2026 — Dataset Capture and First RF Detection Model

### Completed Work

- Created a script to capture spectrogram images for dataset collection.
- Collected an initial set of Wi-Fi spectrogram captures.
- Added further notes to the project plan and limitations sections.
- Manually annotated an initial Wi-Fi dataset.
- Trained a first RF detection model and tested it with partial success.
- Confirmed that the method is viable, although the first dataset was too small and the annotation approach needed improvement.

### Current Objective

Develop a small RF detector that can identify visible signal regions in spectrogram captures.

### Notes

The first model was useful as a proof of concept but was not yet reliable enough for the final dashboard. The next improvement is to increase the dataset size and change the annotation style so that the model identifies the occupied signal band rather than individual short bursts.


## 4 July 2026 — Improved Dataset and Dashboard Inference

### Completed Work

- Annotated a larger spectrogram dataset.
- Trained an improved RF detection model.
- Created an inference example to test the model outside the main dashboard.
- Integrated early detection display into the GUI.
- Increased the dashboard update rate to make the live display more responsive.
- Began adjusting the dataset and annotation approach so Wi-Fi is detected as an occupied channel/band rather than as individual bursts.

### Current Objective

Improve RF detection quality and integrate model results into the live dashboard display.

### Technical Notes

The model returns detections in image coordinates. These detections are converted back into RF frequency values using the known start frequency, stop frequency, and image width. This allows the dashboard to display centre frequency and bandwidth for each detected signal.


## 6 July 2026 — Wi-Fi and Bluetooth Detection Integration

### Completed Work

- Reworked the annotation approach so the detector identifies broader occupied signal regions.
- Added Bluetooth-style detections to the dataset.
- Retrained the model with both Wi-Fi and Bluetooth labels.
- Integrated the improved model into the RAVEN dashboard.
- Confirmed that Wi-Fi bands and narrowband Bluetooth detections could be displayed on the live RF spectrum.
- Added detected signal information to the dashboard, including class, confidence, centre frequency, and bandwidth.

### Current Objective

Improve the usefulness of live inference results by making detections easier to interpret in RF terms.

### Notes

The new detection approach is more useful for the dashboard because it identifies signal occupancy across the frequency axis. This is more meaningful than detecting isolated bursts only.


## 7 July 2026 — Dashboard Layout and Modular GUI Components

### Completed Work

- Improved the main dashboard layout with scan controls on the left, spectrum and spectrogram plots in the centre, and inference information on the right.
- Added a detected signals panel to list current model outputs.
- Added an AI inference status panel.
- Added a placeholder device diagnostics panel along the bottom of the dashboard.
- Moved the inference display into a separate GUI file.
- Moved the diagnostics display into a separate GUI file.
- Added an inference controller to keep worker-thread and inference timing logic out of the main application file.
- Corrected alignment between the live RF spectrum and live spectrogram plots.

### Current Objective

Keep the dashboard maintainable as more features are added.

### Notes

The main application file had started to become too large as inference and diagnostics features were added. Separating display panels and inference control into their own modules makes the application easier to extend, especially for future TensorRT support.


## 8 July 2026 — Wideband Analysis Window and Stepped Scan Foundation

### Completed Work

- Added a separate wideband spectrum analysis window.
- Added wideband scan controls, including start frequency, stop frequency, sample rate, step size, frames per capture, and output folder selection.
- Added a large horizontally scrollable stitched spectrogram display.
- Added an analysis output panel for scan status, frequency coverage, number of captured images, and output information.
- Added a stepped-frequency scan worker in a separate scanning module.
- Implemented stepped tuning across multiple centre frequencies.
- Saved captured scan segments as `.npy` arrays and `.json` metadata files.
- Implemented initial stitched spectrogram generation.
- Resolved image generation issues caused by Matplotlib being used from the worker thread.
- Confirmed successful stitched spectrogram output for smaller test ranges.

### Current Objective

Develop wideband scanning so RAVEN can analyse bands wider than the instantaneous receiver bandwidth.

### Technical Notes

The AIR7201-B cannot view the entire 300 MHz to 6 GHz range at once. The wideband scanner therefore tunes across the requested range in steps. Each capture is trimmed at the edges and then stitched into a larger static spectrogram.


## 9 July 2026 — Full-Band Scan Testing and Preliminary Design Documentation

### Completed Work

- Tested wider stepped-frequency scan ranges.
- Confirmed that the scanner can step through the full target range toward 6 GHz.
- Confirmed that medium-range scans can capture multiple segments and display a stitched result.
- Refined the wideband display layout to improve the stitched spectrogram view and prevent the lower controls from being compressed.
- Removed the visible settling-time control from the interface and kept settling time as an internal scan parameter.
- Began the RAVEN dashboard preliminary design document.
- Added placeholders for dashboard screenshots, system diagrams, signal-flow diagrams, and stitched spectrogram examples.
- Added mathematical design notes covering FFT/PSD calculation, spectrogram formation, AI detection-to-frequency mapping, stepped-frequency scanning, overlap, edge trimming, and stitching logic.
- Exported the preliminary design document to DOCX and PDF.

### Current Objective

Document the current dashboard design and prepare the wideband scanner for AI inference integration.

### Notes

The wideband scanning and live AI detection systems are now both working separately. The next major development step is to run inference on each stepped-frequency capture, convert detections into absolute RF frequency values, and merge overlapping detections across scan steps.