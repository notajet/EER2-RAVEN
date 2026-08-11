"""Device diagnostics display panel for the RAVEN GUI."""

import re

import numpy as np

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from PyQt5.QtCore import QProcess
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


class DiagnosticTrace(FigureCanvasQTAgg):
    """Small diagnostic history plot for the bottom diagnostics panel."""

    def __init__(
        self,
        title,
        minimum=0.0,
        maximum=100.0,
        parent=None,
    ):
        """Initialize one small diagnostic trace."""
        self.figure = Figure(
            figsize=(2.0, 0.55),
            facecolor="#071018",
        )

        super().__init__(
            self.figure
        )

        self.setParent(
            parent
        )

        self.axis = self.figure.add_subplot(
            111
        )

        self.axis.set_facecolor(
            "#071018"
        )

        self.axis.set_xticks([])
        self.axis.set_yticks([])

        for spine in self.axis.spines.values():
            spine.set_visible(
                False
            )

        self.figure.subplots_adjust(
            left=0.02,
            right=0.98,
            top=0.92,
            bottom=0.08,
        )

        self.minimum = float(
            minimum
        )

        self.maximum = float(
            maximum
        )

        self.values = np.zeros(
            40,
            dtype=np.float32,
        )

        self.line, = self.axis.plot(
            self.values,
            linewidth=1.2,
        )

        self.axis.set_xlim(
            0,
            len(self.values) - 1,
        )

        self.axis.set_ylim(
            self.minimum,
            self.maximum,
        )

        self.title = title

        self.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Fixed,
        )

        self.setMinimumHeight(
            34
        )

        self.setMaximumHeight(
            42
        )

    def update_value(
        self,
        value,
    ):
        """Add one diagnostic value to the trace."""
        value = float(
            value
        )

        self.values = np.roll(
            self.values,
            -1,
        )

        self.values[-1] = value

        self.line.set_ydata(
            self.values
        )

        self.draw_idle()

    def reset_trace(self):
        """Clear the diagnostic history."""
        self.values[:] = 0.0

        self.line.set_ydata(
            self.values
        )

        self.draw_idle()


class DiagnosticsPanel(QWidget):
    """Display live AIR7201-B device diagnostic information."""

    def __init__(
        self,
        parent=None,
    ):
        """Initialize the device diagnostics panel."""
        super().__init__(
            parent
        )

        self.setMinimumHeight(
            92
        )

        self.tegrastats_process = None
        self.tegrastats_buffer = ""

        self.diagnostics_frame = QFrame()
        self.diagnostics_frame.setObjectName(
            "diagnosticsFrame"
        )

        layout = QHBoxLayout(
            self
        )

        layout.setContentsMargins(
            0,
            0,
            0,
            0,
        )

        diagnostics_layout = QHBoxLayout(
            self.diagnostics_frame
        )

        diagnostics_layout.setContentsMargins(
            14,
            8,
            14,
            8,
        )

        diagnostics_layout.setSpacing(
            10
        )

        diagnostics_heading = QLabel(
            "DEVICE DIAGNOSTICS"
        )

        diagnostics_heading.setObjectName(
            "panelHeading"
        )

        self.device_label = QLabel(
            "Device: AIR7201-B"
        )

        diagnostics_layout.addWidget(
            diagnostics_heading
        )

        diagnostics_layout.addWidget(
            self.device_label
        )

        self.cpu_widget = self.create_metric_widget(
            "CPU",
            "CPU: --",
            0.0,
            100.0,
        )

        self.gpu_widget = self.create_metric_widget(
            "GPU",
            "GPU: --",
            0.0,
            100.0,
        )

        self.memory_widget = self.create_metric_widget(
            "Memory",
            "Memory: --",
            0.0,
            100.0,
        )

        self.temperature_widget = self.create_metric_widget(
            "Temperature",
            "Temperature: --",
            0.0,
            100.0,
        )

        diagnostics_layout.addWidget(
            self.cpu_widget["frame"],
            1,
        )

        diagnostics_layout.addWidget(
            self.gpu_widget["frame"],
            1,
        )

        diagnostics_layout.addWidget(
            self.memory_widget["frame"],
            1,
        )

        diagnostics_layout.addWidget(
            self.temperature_widget["frame"],
            1,
        )

        layout.addWidget(
            self.diagnostics_frame
        )

        self.start_diagnostics()

    def create_metric_widget(
        self,
        title,
        initial_text,
        minimum,
        maximum,
    ):
        """Create one diagnostic metric with a small history plot."""
        frame = QFrame()
        frame.setObjectName(
            "diagnosticMetricFrame"
        )

        metric_layout = QVBoxLayout(
            frame
        )

        metric_layout.setContentsMargins(
            8,
            5,
            8,
            5,
        )

        metric_layout.setSpacing(
            2
        )

        label = QLabel(
            initial_text
        )

        label.setObjectName(
            "diagnosticText"
        )

        trace = DiagnosticTrace(
            title,
            minimum=minimum,
            maximum=maximum,
        )

        metric_layout.addWidget(
            label
        )

        metric_layout.addWidget(
            trace
        )

        return {
            "frame": frame,
            "label": label,
            "trace": trace,
        }

    def start_diagnostics(self):
        """Start tegrastats and begin receiving device statistics."""
        if self.tegrastats_process is not None:
            return

        self.tegrastats_process = QProcess(
            self
        )

        self.tegrastats_process.setProcessChannelMode(
            QProcess.MergedChannels
        )

        self.tegrastats_process.readyReadStandardOutput.connect(
            self.read_tegrastats_output
        )

        self.tegrastats_process.errorOccurred.connect(
            self.handle_tegrastats_error
        )

        self.tegrastats_process.finished.connect(
            self.handle_tegrastats_finished
        )

        self.tegrastats_process.start(
            "tegrastats",
            [
                "--interval",
                "1000",
            ],
        )

    def stop_diagnostics(self):
        """Stop the tegrastats process."""
        if self.tegrastats_process is None:
            return

        if (
            self.tegrastats_process.state()
            != QProcess.NotRunning
        ):
            self.tegrastats_process.terminate()

            if not self.tegrastats_process.waitForFinished(
                1000
            ):
                self.tegrastats_process.kill()

        self.tegrastats_process = None

    def read_tegrastats_output(self):
        """Read and process new tegrastats output."""
        if self.tegrastats_process is None:
            return

        output = bytes(
            self.tegrastats_process.readAllStandardOutput()
        ).decode(
            "utf-8",
            errors="ignore",
        )

        self.tegrastats_buffer += output

        while "\n" in self.tegrastats_buffer:
            line, self.tegrastats_buffer = (
                self.tegrastats_buffer.split(
                    "\n",
                    1,
                )
            )

            line = line.strip()

            if line:
                self.parse_tegrastats_line(
                    line
                )

    def parse_tegrastats_line(
        self,
        line,
    ):
        """Extract CPU, GPU, RAM and temperature values from tegrastats."""
        cpu_value = self.parse_cpu_usage(
            line
        )

        gpu_value = self.parse_gpu_usage(
            line
        )

        memory_value = self.parse_memory_usage(
            line
        )

        temperature_value = self.parse_temperature(
            line
        )

        self.update_diagnostics(
            cpu=cpu_value,
            gpu=gpu_value,
            memory=memory_value,
            temperature=temperature_value,
        )

    def parse_cpu_usage(
        self,
        line,
    ):
        """Return average CPU utilization across active CPU cores."""
        match = re.search(
            r"CPU\s*\[([^\]]+)\]",
            line,
        )

        if match is None:
            return None

        cpu_section = match.group(
            1
        )

        percentages = []

        for cpu_entry in cpu_section.split(
            ","
        ):
            percentage_match = re.search(
                r"(\d+(?:\.\d+)?)%",
                cpu_entry,
            )

            if percentage_match is None:
                continue

            percentages.append(
                float(
                    percentage_match.group(
                        1
                    )
                )
            )

        if not percentages:
            return None

        return sum(
            percentages
        ) / float(
            len(percentages)
        )

    def parse_gpu_usage(
        self,
        line,
    ):
        """Return Jetson GPU utilization from GR3D_FREQ."""
        match = re.search(
            r"GR3D_FREQ\s+(\d+(?:\.\d+)?)%",
            line,
        )

        if match is None:
            return None

        return float(
            match.group(
                1
            )
        )

    def parse_memory_usage(
        self,
        line,
    ):
        """Return RAM utilization as a percentage."""
        match = re.search(
            r"RAM\s+(\d+)\/(\d+)MB",
            line,
        )

        if match is None:
            return None

        used_memory = float(
            match.group(
                1
            )
        )

        total_memory = float(
            match.group(
                2
            )
        )

        if total_memory <= 0.0:
            return None

        return (
            used_memory
            / total_memory
            * 100.0
        )

    def parse_temperature(
        self,
        line,
    ):
        """
        Return a representative device temperature.

        GPU temperature is preferred because RAVEN performs local
        inference on the embedded GPU. If unavailable, CPU or the
        highest available sensor temperature is used.
        """
        gpu_match = re.search(
            r"GPU@(-?\d+(?:\.\d+)?)C",
            line,
        )

        if gpu_match is not None:
            return float(
                gpu_match.group(
                    1
                )
            )

        cpu_match = re.search(
            r"CPU@(-?\d+(?:\.\d+)?)C",
            line,
        )

        if cpu_match is not None:
            return float(
                cpu_match.group(
                    1
                )
            )

        temperature_matches = re.findall(
            r"[A-Za-z0-9_]+@(-?\d+(?:\.\d+)?)C",
            line,
        )

        if not temperature_matches:
            return None

        temperatures = [
            float(value)
            for value in temperature_matches
        ]

        return max(
            temperatures
        )

    def update_diagnostics(
        self,
        cpu=None,
        gpu=None,
        memory=None,
        temperature=None,
    ):
        """Update the displayed diagnostic values and history plots."""
        if cpu is not None:
            self.cpu_widget["label"].setText(
                "CPU: {:.1f}%".format(
                    cpu
                )
            )

            self.cpu_widget["trace"].update_value(
                cpu
            )

        if gpu is not None:
            self.gpu_widget["label"].setText(
                "GPU: {:.1f}%".format(
                    gpu
                )
            )

            self.gpu_widget["trace"].update_value(
                gpu
            )

        if memory is not None:
            self.memory_widget["label"].setText(
                "Memory: {:.1f}%".format(
                    memory
                )
            )

            self.memory_widget["trace"].update_value(
                memory
            )

        if temperature is not None:
            self.temperature_widget["label"].setText(
                "Temperature: {:.1f}°C".format(
                    temperature
                )
            )

            self.temperature_widget["trace"].update_value(
                temperature
            )

    def handle_tegrastats_error(
        self,
        process_error,
    ):
        """Display a placeholder if tegrastats cannot be started."""
        self.device_label.setText(
            "Device: AIR7201-B | Diagnostics unavailable"
        )

    def handle_tegrastats_finished(
        self,
        exit_code,
        exit_status,
    ):
        """Handle unexpected termination of the diagnostics process."""
        if self.tegrastats_process is None:
            return

        self.device_label.setText(
            "Device: AIR7201-B | Diagnostics stopped"
        )

    def reset(self):
        """Reset diagnostic values and history plots."""
        self.cpu_widget["label"].setText(
            "CPU: --"
        )

        self.gpu_widget["label"].setText(
            "GPU: --"
        )

        self.memory_widget["label"].setText(
            "Memory: --"
        )

        self.temperature_widget["label"].setText(
            "Temperature: --"
        )

        self.cpu_widget["trace"].reset_trace()
        self.gpu_widget["trace"].reset_trace()
        self.memory_widget["trace"].reset_trace()
        self.temperature_widget["trace"].reset_trace()

    def closeEvent(
        self,
        event,
    ):
        """Stop tegrastats when the diagnostics widget closes."""
        self.stop_diagnostics()

        event.accept()