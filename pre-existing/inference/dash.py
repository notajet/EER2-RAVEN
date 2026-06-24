```python
#!/usr/bin/env python3

"""
Initial RAVEN desktop dashboard.

This version provides:
- Basic RF scan controls
- Start and Stop buttons
- Spectrum display placeholder
- CPU usage
- Memory usage
- GPU usage from NVIDIA tegrastats
- Device temperature from NVIDIA tegrastats

The RF spectrum and SoapySDR integration will be added later.
"""

import os
import re
import sys

from PyQt5.QtCore import QProcess, QTimer, Qt
from PyQt5.QtWidgets import (
    QApplication,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)


class RavenMainWindow(QMainWindow):
    """Main window for the RAVEN cognitive RF application."""

    def __init__(self):
        super().__init__()

        self.setWindowTitle("RAVEN — Edge-Based Cognitive RF System")
        self.resize(1200, 750)

        # Values used to calculate CPU usage between updates.
        self.previous_cpu_total = None
        self.previous_cpu_idle = None

        # Buffer used for partial tegrastats output lines.
        self.tegrastats_buffer = ""

        self._build_interface()
        self._start_diagnostics()

    def _build_interface(self):
        """Create the main user interface."""

        central_widget = QWidget()
        main_layout = QHBoxLayout(central_widget)

        # --------------------------------------------------------------
        # Left-side control panel
        # --------------------------------------------------------------
        control_panel = QWidget()
        control_panel.setMaximumWidth(320)
        control_layout = QVBoxLayout(control_panel)

        heading = QLabel("SCAN CONTROL")
        heading.setObjectName("panelHeading")
        control_layout.addWidget(heading)

        form = QFormLayout()

        self.frequency_input = QLineEdit("2400")
        self.sample_rate_input = QLineEdit("31.25")
        self.bandwidth_input = QLineEdit("20")
        self.gain_input = QLineEdit("16")

        form.addRow("Centre frequency (MHz)", self.frequency_input)
        form.addRow("Sample rate (MS/s)", self.sample_rate_input)
        form.addRow("Bandwidth (MHz)", self.bandwidth_input)
        form.addRow("Gain (dB)", self.gain_input)

        control_layout.addLayout(form)

        self.start_button = QPushButton("Start")
        self.stop_button = QPushButton("Stop")

        self.start_button.clicked.connect(self.start_scan)
        self.stop_button.clicked.connect(self.stop_scan)

        control_layout.addWidget(self.start_button)
        control_layout.addWidget(self.stop_button)

        # --------------------------------------------------------------
        # Diagnostics panel
        # --------------------------------------------------------------
        diagnostics_heading = QLabel("DEVICE DIAGNOSTICS")
        diagnostics_heading.setObjectName("panelHeading")
        control_layout.addWidget(diagnostics_heading)

        self.cpu_label = QLabel("CPU: -- %")
        self.gpu_label = QLabel("GPU: -- %")
        self.memory_label = QLabel("Memory: -- %")
        self.temperature_label = QLabel("Temperature: -- °C")

        self.cpu_label.setObjectName("diagnosticLabel")
        self.gpu_label.setObjectName("diagnosticLabel")
        self.memory_label.setObjectName("diagnosticLabel")
        self.temperature_label.setObjectName("diagnosticLabel")

        control_layout.addWidget(self.cpu_label)
        control_layout.addWidget(self.gpu_label)
        control_layout.addWidget(self.memory_label)
        control_layout.addWidget(self.temperature_label)

        control_layout.addStretch()

        # --------------------------------------------------------------
        # Spectrum display placeholder
        # --------------------------------------------------------------
        display_panel = QWidget()
        display_layout = QVBoxLayout(display_panel)

        display_heading = QLabel("LIVE RF SPECTRUM")
        display_heading.setObjectName("panelHeading")
        display_layout.addWidget(display_heading)

        self.spectrum_placeholder = QLabel(
            "Spectrum display placeholder\n\n"
            "Live RF spectrum output will be added after "
            "the device interface is connected."
        )

        self.spectrum_placeholder.setAlignment(Qt.AlignCenter)
        self.spectrum_placeholder.setObjectName("spectrumPlaceholder")

        display_layout.addWidget(self.spectrum_placeholder)

        main_layout.addWidget(control_panel)
        main_layout.addWidget(display_panel, 1)

        self.setCentralWidget(central_widget)

        # --------------------------------------------------------------
        # Status bar
        # --------------------------------------------------------------
        status_bar = QStatusBar()
        status_bar.showMessage("AIR7201-B | Status: Idle")
        self.setStatusBar(status_bar)

        # --------------------------------------------------------------
        # Basic styling
        # --------------------------------------------------------------
        self.setStyleSheet(
            """
            QWidget {
                background-color: #101820;
                color: #e8eef3;
                font-size: 14px;
            }

            #panelHeading {
                color: #22b8e6;
                font-size: 18px;
                font-weight: bold;
                padding-top: 10px;
                padding-bottom: 8px;
            }

            QLineEdit {
                background-color: #1a2732;
                border: 1px solid #3a4c5c;
                border-radius: 3px;
                padding: 7px;
            }

            QPushButton {
                background-color: #087fa8;
                border: none;
                border-radius: 4px;
                padding: 10px;
                font-weight: bold;
            }

            QPushButton:hover {
                background-color: #0b9acb;
            }

            #diagnosticLabel {
                background-color: #18232d;
                border: 1px solid #2d4050;
                padding: 8px;
            }

            #spectrumPlaceholder {
                background-color: #0a1118;
                border: 1px solid #344654;
                color: #8295a5;
                font-size: 16px;
            }
            """
        )

    def _start_diagnostics(self):
        """Start CPU, memory and tegrastats monitoring."""

        # CPU and memory update timer.
        self.diagnostics_timer = QTimer(self)
        self.diagnostics_timer.timeout.connect(
            self.update_cpu_and_memory
        )
        self.diagnostics_timer.start(1000)

        # Start NVIDIA tegrastats as a continuous background process.
        self.tegrastats_process = QProcess(self)

        self.tegrastats_process.readyReadStandardOutput.connect(
            self.read_tegrastats_output
        )

        self.tegrastats_process.readyReadStandardError.connect(
            self.read_tegrastats_error
        )

        tegrastats_path = "/usr/bin/tegrastats"

        if os.path.exists(tegrastats_path):
            self.tegrastats_process.start(
                tegrastats_path,
                ["--interval", "1000"]
            )
        else:
            self.gpu_label.setText("GPU: tegrastats unavailable")
            self.temperature_label.setText(
                "Temperature: tegrastats unavailable"
            )

        # Run the first CPU and memory update immediately.
        self.update_cpu_and_memory()

    def start_scan(self):
        """Handle the Start button."""

        frequency = self.frequency_input.text()
        sample_rate = self.sample_rate_input.text()
        bandwidth = self.bandwidth_input.text()
        gain = self.gain_input.text()

        message = (
            "AIR7201-B | Scan requested | "
            + frequency
            + " MHz | "
            + sample_rate
            + " MS/s | "
            + bandwidth
            + " MHz BW | "
            + gain
            + " dB"
        )

        self.statusBar().showMessage(message)

        self.spectrum_placeholder.setText(
            "Scan requested\n\n"
            "Centre frequency: "
            + frequency
            + " MHz\n"
            "Sample rate: "
            + sample_rate
            + " MS/s\n"
            "Bandwidth: "
            + bandwidth
            + " MHz\n"
            "Gain: "
            + gain
            + " dB"
        )

    def stop_scan(self):
        """Handle the Stop button."""

        self.statusBar().showMessage(
            "AIR7201-B | Status: Stopped"
        )

        self.spectrum_placeholder.setText(
            "Spectrum display placeholder\n\n"
            "Live RF spectrum output will be added after "
            "the device interface is connected."
        )

    def update_cpu_and_memory(self):
        """Read CPU and memory usage from Linux proc files."""

        cpu_usage = self.read_cpu_usage()
        memory_usage = self.read_memory_usage()

        if cpu_usage is not None:
            self.cpu_label.setText(
                "CPU: {:.1f} %".format(cpu_usage)
            )
        else:
            self.cpu_label.setText("CPU: unavailable")

        if memory_usage is not None:
            self.memory_label.setText(
                "Memory: {:.1f} %".format(memory_usage)
            )
        else:
            self.memory_label.setText("Memory: unavailable")

    def read_cpu_usage(self):
        """
        Calculate CPU usage using /proc/stat.

        The first reading establishes a baseline. Usage is calculated from
        the difference between the current and previous readings.
        """

        try:
            with open("/proc/stat", "r") as stat_file:
                first_line = stat_file.readline()

            values = first_line.split()

            if values[0] != "cpu":
                return None

            cpu_values = [int(value) for value in values[1:]]

            idle = cpu_values[3]

            if len(cpu_values) > 4:
                idle += cpu_values[4]

            total = sum(cpu_values)

            if (
                self.previous_cpu_total is None
                or self.previous_cpu_idle is None
            ):
                self.previous_cpu_total = total
                self.previous_cpu_idle = idle
                return 0.0

            total_difference = total - self.previous_cpu_total
            idle_difference = idle - self.previous_cpu_idle

            self.previous_cpu_total = total
            self.previous_cpu_idle = idle

            if total_difference <= 0:
                return 0.0

            usage = (
                100.0
                * (total_difference - idle_difference)
                / total_difference
            )

            return usage

        except (IOError, ValueError, IndexError):
            return None

    def read_memory_usage(self):
        """Calculate memory usage using /proc/meminfo."""

        try:
            memory_values = {}

            with open("/proc/meminfo", "r") as memory_file:
                for line in memory_file:
                    parts = line.split(":")

                    if len(parts) != 2:
                        continue

                    key = parts[0]
                    value_text = parts[1].strip().split()[0]
                    memory_values[key] = int(value_text)

            total_memory = memory_values.get("MemTotal")
            available_memory = memory_values.get("MemAvailable")

            # Older kernels may not provide MemAvailable.
            if available_memory is None:
                free_memory = memory_values.get("MemFree", 0)
                buffers = memory_values.get("Buffers", 0)
                cached = memory_values.get("Cached", 0)

                available_memory = (
                    free_memory + buffers + cached
                )

            if not total_memory:
                return None

            used_memory = total_memory - available_memory

            return 100.0 * used_memory / total_memory

        except (IOError, ValueError):
            return None

    def read_tegrastats_output(self):
        """Read and process output from NVIDIA tegrastats."""

        output_bytes = (
            self.tegrastats_process
            .readAllStandardOutput()
            .data()
        )

        output_text = output_bytes.decode(
            "utf-8",
            errors="ignore"
        )

        self.tegrastats_buffer += output_text

        lines = self.tegrastats_buffer.split("\n")

        # Keep the final incomplete line for the next read.
        self.tegrastats_buffer = lines[-1]

        for line in lines[:-1]:
            self.parse_tegrastats_line(line)

    def parse_tegrastats_line(self, line):
        """Extract GPU activity and temperature from one output line."""

        gpu_match = re.search(
            r"GR3D_FREQ\s+(\d+)%",
            line
        )

        if gpu_match:
            gpu_usage = int(gpu_match.group(1))
            self.gpu_label.setText(
                "GPU: {} %".format(gpu_usage)
            )

        # Prefer the GPU temperature where available.
        temperature_match = re.search(
            r"GPU@([\d.]+)C",
            line
        )

        # Some versions may report CPU temperature instead.
        if not temperature_match:
            temperature_match = re.search(
                r"CPU@([\d.]+)C",
                line
            )

        if temperature_match:
            temperature = float(
                temperature_match.group(1)
            )

            self.temperature_label.setText(
                "Temperature: {:.1f} °C".format(
                    temperature
                )
            )

    def read_tegrastats_error(self):
        """Display an error if tegrastats cannot start."""

        error_bytes = (
            self.tegrastats_process
            .readAllStandardError()
            .data()
        )

        error_text = error_bytes.decode(
            "utf-8",
            errors="ignore"
        ).strip()

        if error_text:
            self.gpu_label.setText("GPU: unavailable")
            self.temperature_label.setText(
                "Temperature: unavailable"
            )

    def closeEvent(self, event):
        """Stop tegrastats when the application closes."""

        if hasattr(self, "tegrastats_process"):
            if (
                self.tegrastats_process.state()
                != QProcess.NotRunning
            ):
                self.tegrastats_process.terminate()

                if not self.tegrastats_process.waitForFinished(1000):
                    self.tegrastats_process.kill()

        event.accept()


def main():
    """Create and start the Qt application."""

    app = QApplication(sys.argv)

    window = RavenMainWindow()
    window.show()

    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
```
