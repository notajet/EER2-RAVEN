"""Device diagnostics panel for Raven GUI."""

from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

class DiagnosticsPanel(QWidget):
    """Display AIR7201-B device diagnostics information in the Raven GUI."""

    def __init__(self, parent=None):
        """initialize the diagnostics panel."""
        super().__init__(parent)

        self.diagnostics_frame = QFrame()
        self.diagnostics_frame.setObjectName("diagnosticsFrame")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        diagnostics_layout = QHBoxLayout(self.diagnostics_frame)
        diagnostics_layout.setContentsMargins(14, 8, 14, 8)
        diagnostics_layout.setSpacing(18)

        diagnostics_heading = QLabel("Device Diagnostics")
        diagnostics_heading.setObjectName("panelHeading")

        # Add labels for device diagnostics information
        self.device_label = QLabel("Device: AIR7201-B")
        self.cpu_label = QLabel("CPU: --")
        self.gpu_label = QLabel("GPU: --")
        self.memory_label = QLabel("Memory: --")
        self.temperature_label = QLabel("Temperature: --")

        # Add the labels to the diagnostics layout
        diagnostics_layout.addWidget(diagnostics_heading)
        diagnostics_layout.addWidget(self.device_label)
        diagnostics_layout.addWidget(self.cpu_label)
        diagnostics_layout.addWidget(self.gpu_label)
        diagnostics_layout.addWidget(self.memory_label)
        diagnostics_layout.addWidget(self.temperature_label)

        diagnostics_layout.addStretch()

        layout.addWidget(self.diagnostics_frame)
    
    def update_diagnostics(self, cpu=None, gpu=None, memory=None, temperature=None):
        """Update the device diagnostics information."""
        if cpu is not None:
            self.cpu_label.setText("CPU: {:.1f}%".format(cpu))
        if gpu is not None:
            self.gpu_label.setText("GPU: {:.1f}%".format(gpu))
        if memory is not None:
            self.memory_label.setText("Memory: {:.1f}%".format(memory))
        if temperature is not None:
            self.temperature_label.setText("Temperature: {:.1f}°C".format(temperature))

    def reset(self):
        """Reset the device diagnostics information."""
        self.cpu_label.setText("CPU: --")
        self.gpu_label.setText("GPU: --")
        self.memory_label.setText("Memory: --")
        self.temperature_label.setText("Temperature: --")