#!/usr/bin/env python3

"""
Experimental RAVEN dashboard.

Functions:
- AIR7201-B receiver controls
- Live RF spectrum
- Scrolling RF spectrogram
- CPU usage
- Memory usage
- GPU usage
- GPU temperature

This is an early test version using PyQt5, Matplotlib and SoapySDR.
"""

import os
import re
import sys

import numpy as np

import SoapySDR
from SoapySDR import SOAPY_SDR_CS16, SOAPY_SDR_RX

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from PyQt5.QtCore import QProcess, QTimer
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


class SpectrumCanvas(FigureCanvasQTAgg):
    """Matplotlib canvas containing a spectrum and spectrogram."""

    def __init__(self, parent=None):
        self.figure = Figure(
            figsize=(9, 7),
            facecolor="#0a1118",
        )

        FigureCanvasQTAgg.__init__(
            self,
            self.figure,
        )

        self.setParent(parent)

        self.spectrum_axis = self.figure.add_subplot(211)
        self.spectrogram_axis = self.figure.add_subplot(212)

        self.spectrum_line = None
        self.spectrogram_image = None

        self.apply_dark_style()

        self.figure.tight_layout(
            pad=3.0
        )

    def apply_dark_style(self):
        """Apply the RAVEN dark appearance to both plots."""

        for axis in [
            self.spectrum_axis,
            self.spectrogram_axis,
        ]:
            axis.set_facecolor(
                "#071018"
            )

            axis.tick_params(
                colors="#9fb3c3"
            )

            axis.xaxis.label.set_color(
                "#c8d4dc"
            )

            axis.yaxis.label.set_color(
                "#c8d4dc"
            )

            axis.title.set_color(
                "#22b8e6"
            )

            axis.grid(
                True,
                color="#263b49",
                alpha=0.6,
            )

            for spine in axis.spines.values():
                spine.set_color(
                    "#344654"
                )

    def initialise_plots(
        self,
        frequency_axis_mhz,
        initial_spectrum,
        spectrogram_data,
    ):
        """Create the initial spectrum and spectrogram plots."""

        self.spectrum_axis.clear()
        self.spectrogram_axis.clear()

        self.apply_dark_style()

        self.spectrum_line, = self.spectrum_axis.plot(
            frequency_axis_mhz,
            initial_spectrum,
            color="#22b8e6",
            linewidth=1.0,
        )

        self.spectrum_axis.set_title(
            "LIVE RF SPECTRUM"
        )

        self.spectrum_axis.set_xlabel(
            "Frequency (MHz)"
        )

        self.spectrum_axis.set_ylabel(
            "Power (dB)"
        )

        frequency_minimum = frequency_axis_mhz[0]
        frequency_maximum = frequency_axis_mhz[-1]

        self.spectrogram_image = self.spectrogram_axis.imshow(
            spectrogram_data,
            aspect="auto",
            origin="lower",
            cmap="inferno",
            extent=[
                frequency_minimum,
                frequency_maximum,
                0,
                spectrogram_data.shape[0],
            ],
        )

        self.spectrogram_axis.set_title(
            "RF SPECTROGRAM"
        )

        self.spectrogram_axis.set_xlabel(
            "Frequency (MHz)"
        )

        self.spectrogram_axis.set_ylabel(
            "Recent captures"
        )

        self.figure.tight_layout(
            pad=3.0
        )

        self.draw()

    def update_plots(
        self,
        frequency_axis_mhz,
        spectrum_data,
        spectrogram_data,
    ):
        """Update the existing spectrum and spectrogram."""

        if self.spectrum_line is None:
            self.initialise_plots(
                frequency_axis_mhz,
                spectrum_data,
                spectrogram_data,
            )
            return

        self.spectrum_line.set_xdata(
            frequency_axis_mhz
        )

        self.spectrum_line.set_ydata(
            spectrum_data
        )

        self.spectrum_axis.set_xlim(
            frequency_axis_mhz[0],
            frequency_axis_mhz[-1],
        )

        spectrum_minimum = np.min(
            spectrum_data
        )

        spectrum_maximum = np.max(
            spectrum_data
        )

        self.spectrum_axis.set_ylim(
            spectrum_minimum - 5,
            spectrum_maximum + 5,
        )

        self.spectrogram_image.set_data(
            spectrogram_data
        )

        self.spectrogram_image.set_extent(
            [
                frequency_axis_mhz[0],
                frequency_axis_mhz[-1],
                0,
                spectrogram_data.shape[0],
            ]
        )

        valid_history = spectrogram_data[
            np.isfinite(spectrogram_data)
        ]

        if valid_history.size > 0:
            colour_minimum = np.percentile(
                valid_history,
                5,
            )

            colour_maximum = np.percentile(
                valid_history,
                99,
            )

            if colour_maximum <= colour_minimum:
                colour_maximum = (
                    colour_minimum + 1.0
                )

            self.spectrogram_image.set_clim(
                colour_minimum,
                colour_maximum,
            )

        self.draw_idle()


class RavenMainWindow(QMainWindow):
    """Main RAVEN dashboard window."""

    def __init__(self):
        super().__init__()

        self.setWindowTitle(
            "RAVEN — Edge-Based Cognitive RF System"
        )

        self.resize(
            1250,
            800,
        )

        self.sdr = None
        self.rx_stream = None
        self.is_receiving = False

        self.number_of_samples = 16384
        self.display_bins = 1024
        self.history_rows = 80

        self.spectrogram_history = np.zeros(
            (
                self.history_rows,
                self.display_bins,
            ),
            dtype=np.float32,
        )

        self.previous_cpu_total = None
        self.previous_cpu_idle = None

        self.tegrastats_buffer = ""

        self.build_interface()
        self.start_diagnostics()

    def build_interface(self):
        """Create the dashboard interface."""

        central_widget = QWidget()
        main_layout = QHBoxLayout(
            central_widget
        )

        main_layout.setContentsMargins(
            18,
            12,
            18,
            12,
        )

        main_layout.setSpacing(
            18
        )

        # ----------------------------------------------------------
        # Left control panel
        # ----------------------------------------------------------

        control_panel = QWidget()
        control_panel.setMaximumWidth(
            310
        )

        control_layout = QVBoxLayout(
            control_panel
        )

        control_layout.setContentsMargins(
            0,
            0,
            0,
            0,
        )

        scan_heading = QLabel(
            "SCAN CONTROL"
        )

        scan_heading.setObjectName(
            "panelHeading"
        )

        control_layout.addWidget(
            scan_heading
        )

        settings_form = QFormLayout()

        self.frequency_input = QLineEdit(
            "2400"
        )

        self.sample_rate_input = QLineEdit(
            "31.25"
        )

        self.bandwidth_input = QLineEdit(
            "20"
        )

        settings_form.addRow(
            "Centre frequency (MHz)",
            self.frequency_input,
        )

        settings_form.addRow(
            "Sample rate (MS/s)",
            self.sample_rate_input,
        )

        settings_form.addRow(
            "Bandwidth (MHz)",
            self.bandwidth_input,
        )

        control_layout.addLayout(
            settings_form
        )

        self.agc_label = QLabel(
            "Gain control: Automatic"
        )

        self.agc_label.setObjectName(
            "informationLabel"
        )

        control_layout.addWidget(
            self.agc_label
        )

        self.start_button = QPushButton(
            "Start"
        )

        self.stop_button = QPushButton(
            "Stop"
        )

        self.start_button.clicked.connect(
            self.start_receiver
        )

        self.stop_button.clicked.connect(
            self.stop_receiver
        )

        control_layout.addWidget(
            self.start_button
        )

        control_layout.addWidget(
            self.stop_button
        )

        diagnostics_heading = QLabel(
            "DEVICE DIAGNOSTICS"
        )

        diagnostics_heading.setObjectName(
            "panelHeading"
        )

        control_layout.addWidget(
            diagnostics_heading
        )

        self.cpu_label = QLabel(
            "CPU: -- %"
        )

        self.gpu_label = QLabel(
            "GPU: -- %"
        )

        self.memory_label = QLabel(
            "Memory: -- %"
        )

        self.temperature_label = QLabel(
            "Temperature: -- °C"
        )

        diagnostic_labels = [
            self.cpu_label,
            self.gpu_label,
            self.memory_label,
            self.temperature_label,
        ]

        for label in diagnostic_labels:
            label.setObjectName(
                "diagnosticLabel"
            )

            control_layout.addWidget(
                label
            )

        control_layout.addStretch()

        # ----------------------------------------------------------
        # Spectrum and spectrogram panel
        # ----------------------------------------------------------

        display_panel = QWidget()

        display_panel.setObjectName(
            "displayPanel"
        )

        display_layout = QVBoxLayout(
            display_panel
        )

        display_layout.setContentsMargins(
            8,
            8,
            8,
            8,
        )

        self.spectrum_canvas = SpectrumCanvas(
            display_panel
        )

        display_layout.addWidget(
            self.spectrum_canvas
        )

        main_layout.addWidget(
            control_panel
        )

        main_layout.addWidget(
            display_panel,
            1,
        )

        self.setCentralWidget(
            central_widget
        )

        status_bar = QStatusBar()

        status_bar.showMessage(
            "AIR7201-B | Status: Idle"
        )

        self.setStatusBar(
            status_bar
        )

        self.setStyleSheet(
            """
            QMainWindow {
                background-color: #0d1821;
            }

            QWidget {
                background-color: #0d1821;
                color: #e8eef3;
                font-size: 14px;
            }

            #displayPanel {
                background-color: #0a1118;
                border: 1px solid #263b49;
            }

            #panelHeading {
                color: #22b8e6;
                font-size: 18px;
                font-weight: bold;
                padding-top: 10px;
                padding-bottom: 8px;
            }

            #informationLabel {
                color: #8295a5;
                padding: 5px;
            }

            QLineEdit {
                background-color: #162631;
                border: 1px solid #355063;
                border-radius: 3px;
                padding: 7px;
                color: #e8eef3;
            }

            QLineEdit:focus {
                border: 1px solid #22b8e6;
            }

            QPushButton {
                background-color: #078eb8;
                border: none;
                border-radius: 4px;
                padding: 10px;
                color: white;
                font-weight: bold;
            }

            QPushButton:hover {
                background-color: #0aa4d4;
            }

            QPushButton:pressed {
                background-color: #066b8c;
            }

            #diagnosticLabel {
                background-color: #162631;
                border: 1px solid #355063;
                padding: 8px;
            }

            QStatusBar {
                background-color: #071018;
                color: #aebfca;
            }
            """
        )

        self.receive_timer = QTimer(
            self
        )

        self.receive_timer.timeout.connect(
            self.update_rf_display
        )

    def start_receiver(self):
        """Configure the AIR7201-B and begin receiving samples."""

        if self.is_receiving:
            return

        try:
            centre_frequency = (
                float(
                    self.frequency_input.text()
                )
                * 1e6
            )

            sample_rate = (
                float(
                    self.sample_rate_input.text()
                )
                * 1e6
            )

            bandwidth = (
                float(
                    self.bandwidth_input.text()
                )
                * 1e6
            )

        except ValueError:
            self.statusBar().showMessage(
                "Invalid receiver settings"
            )
            return

        self.start_button.setEnabled(
            False
        )

        try:
            self.sdr = SoapySDR.Device(
                {
                    "driver": "SoapyAIRT"
                }
            )

            self.sdr.setSampleRate(
                SOAPY_SDR_RX,
                0,
                sample_rate,
            )

            self.sdr.setFrequency(
                SOAPY_SDR_RX,
                0,
                centre_frequency,
            )

            try:
                self.sdr.setBandwidth(
                    SOAPY_SDR_RX,
                    0,
                    bandwidth,
                )

            except Exception as error:
                print(
                    "Bandwidth setting not accepted: {}".format(
                        error
                    )
                )

            # Use automatic gain control for the initial live test.
            self.sdr.setGainMode(
                SOAPY_SDR_RX,
                0,
                True,
            )

            self.rx_stream = self.sdr.setupStream(
                SOAPY_SDR_RX,
                SOAPY_SDR_CS16,
                [0],
            )

            self.sdr.activateStream(
                self.rx_stream
            )

            self.current_centre_frequency = (
                centre_frequency
            )

            self.current_sample_rate = (
                sample_rate
            )

            self.spectrogram_history.fill(
                0.0
            )

            self.spectrum_canvas.spectrum_line = None
            self.spectrum_canvas.spectrogram_image = None

            self.is_receiving = True

            # Approximately four updates per second.
            self.receive_timer.start(
                250
            )

            self.statusBar().showMessage(
                "AIR7201-B | Status: Receiving at {:.3f} MHz".format(
                    centre_frequency / 1e6
                )
            )

        except Exception as error:
            self.statusBar().showMessage(
                "Receiver error: {}".format(
                    error
                )
            )

            self.close_receiver()

    def stop_receiver(self):
        """Stop the live receiver."""

        self.receive_timer.stop()
        self.close_receiver()

        self.statusBar().showMessage(
            "AIR7201-B | Status: Stopped"
        )

    def close_receiver(self):
        """Close the active SoapySDR stream."""

        self.is_receiving = False

        if (
            self.sdr is not None
            and self.rx_stream is not None
        ):
            try:
                self.sdr.deactivateStream(
                    self.rx_stream
                )
            except Exception:
                pass

            try:
                self.sdr.closeStream(
                    self.rx_stream
                )
            except Exception:
                pass

        self.rx_stream = None
        self.sdr = None

        self.start_button.setEnabled(
            True
        )

    def update_rf_display(self):
        """Receive one block and update both RF plots."""

        if not self.is_receiving:
            return

        rx_buffer = np.empty(
            2 * self.number_of_samples,
            dtype=np.int16,
        )

        try:
            result = self.sdr.readStream(
                self.rx_stream,
                [rx_buffer],
                self.number_of_samples,
                timeoutUs=200000,
            )

        except Exception as error:
            self.statusBar().showMessage(
                "Read error: {}".format(
                    error
                )
            )

            self.stop_receiver()
            return

        received_samples = result.ret

        if received_samples <= 0:
            self.statusBar().showMessage(
                "No samples received: {}".format(
                    received_samples
                )
            )
            return

        rx_buffer = rx_buffer[
            :2 * received_samples
        ]

        i_samples = rx_buffer[
            0::2
        ].astype(
            np.float32
        )

        q_samples = rx_buffer[
            1::2
        ].astype(
            np.float32
        )

        complex_samples = (
            i_samples
            + 1j * q_samples
        ) / 32768.0

        complex_samples = (
            complex_samples
            - np.mean(complex_samples)
        )

        window = np.hanning(
            received_samples
        )

        windowed_samples = (
            complex_samples
            * window
        )

        fft_result = np.fft.fftshift(
            np.fft.fft(
                windowed_samples
            )
        )

        window_power = np.sum(
            window ** 2
        )

        power_spectral_density = (
            np.abs(fft_result) ** 2
        ) / (
            self.current_sample_rate
            * window_power
        )

        spectrum_db = (
            10.0
            * np.log10(
                power_spectral_density
                + 1e-20
            )
        )

        frequency_offsets = np.fft.fftshift(
            np.fft.fftfreq(
                received_samples,
                d=1.0
                / self.current_sample_rate,
            )
        )

        if len(spectrum_db) >= self.display_bins:
            start_index = (
                len(spectrum_db)
                // 2
                - self.display_bins
                // 2
            )

            end_index = (
                start_index
                + self.display_bins
            )

            display_spectrum = spectrum_db[
                start_index:end_index
            ]

            display_offsets = frequency_offsets[
                start_index:end_index
            ]

        else:
            display_spectrum = np.interp(
                np.linspace(
                    0,
                    len(spectrum_db) - 1,
                    self.display_bins,
                ),
                np.arange(
                    len(spectrum_db)
                ),
                spectrum_db,
            )

            display_offsets = np.linspace(
                frequency_offsets[0],
                frequency_offsets[-1],
                self.display_bins,
            )

        frequency_axis_mhz = (
            self.current_centre_frequency
            + display_offsets
        ) / 1e6

        self.spectrogram_history = np.roll(
            self.spectrogram_history,
            -1,
            axis=0,
        )

        self.spectrogram_history[
            -1,
            :
        ] = display_spectrum

        self.spectrum_canvas.update_plots(
            frequency_axis_mhz,
            display_spectrum,
            self.spectrogram_history,
        )

    def start_diagnostics(self):
        """Begin device diagnostic monitoring."""

        self.diagnostics_timer = QTimer(
            self
        )

        self.diagnostics_timer.timeout.connect(
            self.update_cpu_and_memory
        )

        self.diagnostics_timer.start(
            1000
        )

        self.tegrastats_process = QProcess(
            self
        )

        self.tegrastats_process.readyReadStandardOutput.connect(
            self.read_tegrastats_output
        )

        tegrastats_path = (
            "/usr/bin/tegrastats"
        )

        if os.path.exists(
            tegrastats_path
        ):
            self.tegrastats_process.start(
                tegrastats_path,
                [
                    "--interval",
                    "1000",
                ],
            )

        else:
            self.gpu_label.setText(
                "GPU: unavailable"
            )

            self.temperature_label.setText(
                "Temperature: unavailable"
            )

        self.update_cpu_and_memory()

    def update_cpu_and_memory(self):
        """Update CPU and memory labels."""

        cpu_usage = self.read_cpu_usage()
        memory_usage = self.read_memory_usage()

        if cpu_usage is not None:
            self.cpu_label.setText(
                "CPU: {:.1f} %".format(
                    cpu_usage
                )
            )

        else:
            self.cpu_label.setText(
                "CPU: unavailable"
            )

        if memory_usage is not None:
            self.memory_label.setText(
                "Memory: {:.1f} %".format(
                    memory_usage
                )
            )

        else:
            self.memory_label.setText(
                "Memory: unavailable"
            )

    def read_cpu_usage(self):
        """Calculate CPU use from /proc/stat."""

        try:
            with open(
                "/proc/stat",
                "r",
            ) as stat_file:
                values = (
                    stat_file.readline().split()
                )

            cpu_values = [
                int(value)
                for value in values[1:]
            ]

            idle = cpu_values[3]

            if len(cpu_values) > 4:
                idle += cpu_values[4]

            total = sum(
                cpu_values
            )

            if self.previous_cpu_total is None:
                self.previous_cpu_total = total
                self.previous_cpu_idle = idle
                return 0.0

            total_difference = (
                total
                - self.previous_cpu_total
            )

            idle_difference = (
                idle
                - self.previous_cpu_idle
            )

            self.previous_cpu_total = total
            self.previous_cpu_idle = idle

            if total_difference <= 0:
                return 0.0

            return (
                100.0
                * (
                    total_difference
                    - idle_difference
                )
                / total_difference
            )

        except Exception:
            return None

    def read_memory_usage(self):
        """Calculate memory use from /proc/meminfo."""

        try:
            memory_values = {}

            with open(
                "/proc/meminfo",
                "r",
            ) as memory_file:
                for line in memory_file:
                    parts = line.split(
                        ":"
                    )

                    if len(parts) != 2:
                        continue

                    key = parts[0]

                    value = int(
                        parts[1]
                        .strip()
                        .split()[0]
                    )

                    memory_values[
                        key
                    ] = value

            total_memory = memory_values.get(
                "MemTotal"
            )

            available_memory = memory_values.get(
                "MemAvailable"
            )

            if available_memory is None:
                available_memory = (
                    memory_values.get(
                        "MemFree",
                        0,
                    )
                    + memory_values.get(
                        "Buffers",
                        0,
                    )
                    + memory_values.get(
                        "Cached",
                        0,
                    )
                )

            if not total_memory:
                return None

            return (
                100.0
                * (
                    total_memory
                    - available_memory
                )
                / total_memory
            )

        except Exception:
            return None

    def read_tegrastats_output(self):
        """Read GPU use and temperature."""

        output_bytes = (
            self.tegrastats_process
            .readAllStandardOutput()
            .data()
        )

        output_text = output_bytes.decode(
            "utf-8",
            errors="ignore",
        )

        self.tegrastats_buffer += (
            output_text
        )

        lines = self.tegrastats_buffer.split(
            "\n"
        )

        self.tegrastats_buffer = (
            lines[-1]
        )

        for line in lines[:-1]:
            gpu_match = re.search(
                r"GR3D_FREQ\s+(\d+)%",
                line,
            )

            temperature_match = re.search(
                r"GPU@([\d.]+)C",
                line,
            )

            if gpu_match:
                self.gpu_label.setText(
                    "GPU: {} %".format(
                        gpu_match.group(1)
                    )
                )

            if temperature_match:
                self.temperature_label.setText(
                    "Temperature: {} °C".format(
                        temperature_match.group(1)
                    )
                )

    def closeEvent(self, event):
        """Cleanly stop the receiver and diagnostics."""

        self.receive_timer.stop()
        self.close_receiver()

        if hasattr(
            self,
            "tegrastats_process",
        ):
            self.tegrastats_process.terminate()

            if not self.tegrastats_process.waitForFinished(
                1000
            ):
                self.tegrastats_process.kill()

        event.accept()


def main():
    """Start the RAVEN dashboard."""

    app = QApplication(
        sys.argv
    )

    window = RavenMainWindow()
    window.show()

    return app.exec_()


if __name__ == "__main__":
    sys.exit(
        main()
    )

