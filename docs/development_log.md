# RAVEN Development Log

## 24 June 2026 — GUI Foundation

### Existing Baseline

- Connected to the AIR7201-B through Ethernet and SSH.
- Configured XQuartz using trusted X11 forwarding.
- Successfully executed the Deepwave Python receive example.
- Displayed live time-domain I/Q samples and an FFT spectrum on the Mac.
- Confirmed that SoapySDR and the AIR7201-B receiver are operational.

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