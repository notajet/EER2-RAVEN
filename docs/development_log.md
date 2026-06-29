# RAVEN Development Log

## 24 June 2026 — GUI Foundation

### Existing Baseline

- Connected to the AIR7201-B through Ethernet and SSH.
- Configured XQuartz using trusted X11 forwarding.
- Successfully executed the Deepwave Python receive example.
- Displayed live time-domain I/Q samples and an FFT spectrum on the Mac.
- Confirmed that SoapySDR and the AIR7201-B receiver are operational.

### Completed Work

- Created the initial PyQt5 RAVEN interface.
- Added scan controls, Start and Stop buttons, a spectrum placeholder, and a status display.
- Reorganised the repository into `examples`, `raven`, `docs`, and `pre-existing`.
- Created standalone receiver, I/Q recording, and PSD examples.
- Successfully captured 16,384 complex samples and displayed a PSD centred at 2.4 GHz.
- Checked the device storage and confirmed approximately 15 GB remains available.

### Current Objective

Develop the first native RAVEN desktop application using Qt and PyQtGraph.

### Initial GUI Milestone

The first version will contain:

- a main RAVEN application window;
- a scan-control panel;
- an empty spectrum display;
- Start and Stop controls;
- a device-status indicator.

Live SDR integration will be added after the interface foundation is confirmed.
