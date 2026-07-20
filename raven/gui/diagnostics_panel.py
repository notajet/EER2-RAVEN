"""Device diagnostics display panel for the RAVEN GUI."""

import numpy as np

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure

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

    def __init__(self, title, parent=None):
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

        self.values = np.zeros(
            40,
            dtype=np.float32,
        )

        self.line, = self.axis.plot(
            self.values,
            linewidth=1.0,
        )

        self.axis.set_ylim(
            0,
            100,
        )

        self.title = title

        self.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Fixed,
        )

        self.setMinimumHeight(
            34
        )


    def update_value(self, value):
        """Add one diagnostic value to the trace."""
        self.values = np.roll(
            self.values,
            -1,
        )

        self.values[-1] = float(
            value
        )

        self.line.set_ydata(
            self.values
        )

        self.draw_idle()


class DiagnosticsPanel(QWidget):
    """Display AIR7201-B device diagnostic information."""

    def __init__(self, parent=None):
        """Initialize the device diagnostics panel."""
        super().__init__(
            parent
        )

        self.setMinimumHeight(
            92
        )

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
        )

        self.gpu_widget = self.create_metric_widget(
            "GPU",
            "GPU: --",
        )

        self.memory_widget = self.create_metric_widget(
            "Memory",
            "Memory: --",
        )

        self.temperature_widget = self.create_metric_widget(
            "Temp",
            "Temperature: --",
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


    def create_metric_widget(
        self,
        title,
        initial_text,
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
            title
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


    def update_diagnostics(
        self,
        cpu=None,
        gpu=None,
        memory=None,
        temperature=None,
    ):
        """Update the displayed diagnostic values."""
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


    def reset(self):
        """Reset diagnostic values to placeholders."""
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