"""RAVEN RF System GUI Application"""
import sys
import numpy as np
from PyQt5.QtCore import QTimer

from PyQt5.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from gui.spectrum_widget import SpectrumWidget
from radio.receiver import AirReceiver


class MainWindow(QMainWindow):
    """Main window for the RAVEN GUI application."""

    def __init__(self):
        """Initialize the main window of the RAVEN GUI application."""
        # Main vertical layout for the entire dashboard.
        layout = QVBoxLayout()

        # ---------------------------------------------------------
        # Header
        # ---------------------------------------------------------

        header_label = QLabel(
            "RAVEN — Edge-Based Cognitive RF System"
        )
        header_label.setObjectName("headerLabel")

        layout.addWidget(header_label)

        # ---------------------------------------------------------
        # Main dashboard area
        # ---------------------------------------------------------

        dashboard_layout = QHBoxLayout()

        control_panel = QFrame()
        control_panel.setObjectName("panel")

        control_layout = QVBoxLayout(control_panel)

        plot_panel = QFrame()
        plot_panel.setObjectName("panel")

        plot_layout = QVBoxLayout(plot_panel)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        # ---------------------------------------------------------
        # Left control panel
        # ---------------------------------------------------------

        control_title = QLabel("SCAN CONTROL")
        control_title.setObjectName("panelHeading")
        control_layout.addWidget(control_title)

        control_layout.addWidget(
            QLabel("Centre Frequency (MHz)")
        )

        self.frequency_input = QLineEdit()
        self.frequency_input.setText("2400")
        control_layout.addWidget(self.frequency_input)

        control_layout.addWidget(
            QLabel("Sample Rate (MS/s)")
        )

        self.sample_rate_input = QLineEdit()
        self.sample_rate_input.setText("31.25")
        control_layout.addWidget(self.sample_rate_input)

        self.start_button = QPushButton("Start")
        self.stop_button = QPushButton("Stop")

        control_layout.addWidget(self.start_button)
        control_layout.addWidget(self.stop_button)

        self.status_label = QLabel("Status: Idle")
        control_layout.addWidget(self.status_label)

        control_layout.addStretch()

        # ---------------------------------------------------------
        # Centre spectrum and spectrogram panel
        # ---------------------------------------------------------

        self.spectrum_widget = SpectrumWidget()
        plot_layout.addWidget(self.spectrum_widget)

        self.spectrogram_widget = SpectrogramWidget()
        plot_layout.addWidget(self.spectrogram_widget)

        # ---------------------------------------------------------
        # Right placeholder panels
        # ---------------------------------------------------------

        detections_panel = QFrame()
        detections_panel.setObjectName("panel")

        detections_layout = QVBoxLayout(detections_panel)

        detections_title = QLabel("DETECTED SIGNALS")
        detections_title.setObjectName("panelHeading")

        detections_placeholder = QLabel(
            "Detected signals will appear here"
        )

        detections_layout.addWidget(detections_title)
        detections_layout.addWidget(detections_placeholder)
        detections_layout.addStretch()

        inference_panel = QFrame()
        inference_panel.setObjectName("panel")

        inference_layout = QVBoxLayout(inference_panel)

        inference_title = QLabel("AI INFERENCE STATUS")
        inference_title.setObjectName("panelHeading")

        inference_placeholder = QLabel(
            "AI inference information will appear here"
        )

        inference_layout.addWidget(inference_title)
        inference_layout.addWidget(inference_placeholder)
        inference_layout.addStretch()

        right_layout.addWidget(detections_panel)
        right_layout.addWidget(inference_panel)

        # Add the three main columns.
        dashboard_layout.addWidget(control_panel, 1)
        dashboard_layout.addWidget(plot_panel, 3)
        dashboard_layout.addWidget(right_panel, 1)

        layout.addLayout(dashboard_layout)

        # ---------------------------------------------------------
        # Bottom diagnostics placeholder
        # ---------------------------------------------------------

        diagnostics_panel = QFrame()
        diagnostics_panel.setObjectName("panel")

        diagnostics_layout = QHBoxLayout(diagnostics_panel)

        diagnostics_title = QLabel("DEVICE DIAGNOSTICS")
        diagnostics_title.setObjectName("panelHeading")

        diagnostics_placeholder = QLabel(
            "CPU: --    GPU: --    Memory: --    Temperature: --"
        )

        diagnostics_layout.addWidget(diagnostics_title)
        diagnostics_layout.addWidget(diagnostics_placeholder)
        diagnostics_layout.addStretch()

        layout.addWidget(diagnostics_panel)

        # ---------------------------------------------------------
        # Existing receiver setup
        # ---------------------------------------------------------

        self.receiver = None

        self.spectrum_timer = QTimer()
        self.spectrum_timer.timeout.connect(
            self.update_live_spectrum
        )

        self.test_position = 0.0

        self.start_button.clicked.connect(
            self.start_scan
        )

        self.stop_button.clicked.connect(
            self.stop_scan
        )

        widget = QWidget()
        widget.setLayout(layout)


    def update_test_spectrum(self):
        """Generate temporary spectrum data for testing the graph. Remove later when you have have the live spectrum"""
        # Generate a test spectrum with a moving peak
        frequency_data = np.linspace(2350, 2450, 1000,)
        noise = np.random.normal(-155, 3, 1000,)
        moving_frequency = 2400 + 20 * np.sin(self.test_position)
        signal_peak = 35 * np.exp(-0.5 * ((frequency_data - moving_frequency) / 1.5) ** 2)

        power_data = noise + signal_peak

        # Update the spectrum widget with the generated test data
        self .spectrum_widget.update_spectrum(frequency_data, power_data)

        self.test_position += 0.1

    def update_live_spectrum(self):
        """Read and display one live PSD frame from the receiver."""
        if self.receiver is None:
            return
        
        frequency_data, power_data = self.receiver.get_spectrum()

        if frequency_data is None or power_data is None:
            return
        
        self.spectrum_widget.update_spectrum(frequency_data, power_data)

    def start_scan(self):
        """Start the scanning process and update the status label. Start the AIR7201-B receiver."""
        # self.status_label.setText("Status: Running")
        # self.spectrum_timer.start(200)
        try:
            centre_frequency = float(self.frequency_input.text()) * 1e6
            sample_rate = float(self.sample_rate_input.text()) * 1e6

        except ValueError:
            self.status_label.setText("Status: Invalid settings")
            return
        
        try:
            self.receiver = AirReceiver(
                centre_frequency=centre_frequency,
                sample_rate=sample_rate,
            )

            self.receiver.start()
            self.spectrum_timer.start(500)  # Update the spectrum every 500 ms
            self.status_label.setText("Status: Receiving")

        except Exception as error:
            self.status_label.setText("Status: Receiver error")
            print("Receiver error:", error)

    def stop_scan(self):
        """Stop the scanning process and update the status label. Stop the AIR7201-B receiver."""
        self.spectrum_timer.stop()

        if self.receiver is not None:
            self.receiver.stop()
            self.receiver = None

        self.status_label.setText("Status: Stopped")
        


app = QApplication(sys.argv)

window = MainWindow()
window.show()

app.exec()
