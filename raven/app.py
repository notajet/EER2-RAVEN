
"""RAVEN RF System GUI Application"""
import sys
import numpy as np
from PyQt5.QtCore import QTimer

from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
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
        super().__init__()

        self.setWindowTitle("RAVEN")
        self.resize(900, 700)
        self.setMinimumSize(200, 160)

        layout = QVBoxLayout()

        title = QLabel("RAVEN RF System")
        layout.addWidget(title)

        layout.addWidget(QLabel("Centre Frequency (MHz)"))

        self.frequency_input = QLineEdit()
        self.frequency_input.setText("2400")
        layout.addWidget(self.frequency_input)

        layout.addWidget(QLabel("Sample Rate (MS/s)"))

        self.sample_rate_input = QLineEdit()
        self.sample_rate_input.setText("31.25")
        layout.addWidget(self.sample_rate_input)

        self.start_button = QPushButton("Start")
        self.stop_button = QPushButton("Stop")

        layout.addWidget(self.start_button)
        layout.addWidget(self.stop_button)

        self.status_label = QLabel("Status: Idle")
        layout.addWidget(self.status_label)

        ###============================================
        # Add the spectrum widget to the layout
        self.spectrum_widget = SpectrumWidget()
        layout.addWidget(self.spectrum_widget)  

        self.receiver = None

        self.spectrum_timer = QTimer()
        self.spectrum_timer.timeout.connect(self.update_live_spectrum)

        self.test_position = 0.0
        ###============================================

        self.start_button.clicked.connect(self.start_scan)

        self.stop_button.clicked.connect(self.stop_scan)

        widget = QWidget()
        widget.setLayout(layout)

        self.setStyleSheet(
            """
            QMainWindow {
                background-color: #05090d;
            }

            QWidget {
                background-color: #05090d;
                color: white;
                font-size: 14px;
            }

            QLineEdit {
                background-color: #102431;
                border: 1px solid #1fa8d1;
                border-radius: 4px;
                padding: 8px;
                color: white;
            }

            QPushButton {
                background-color: #0b6f91;
                border: 1px solid #20b7e5;
                border-radius: 4px;
                padding: 9px;
                color: white;
                font-weight: bold;
            }

            QPushButton:hover {
                background-color: #108cb5;
            }

            QLabel {
                color: #d9edf5;
            }

            /* Added dashboard styling */

            #dashboardHeader {
                background-color: #09141d;
                border: 1px solid #234253;
                border-radius: 4px;
                color: #e8eef3;
                font-size: 20px;
                font-weight: bold;
                padding: 10px;
            }

            #dashboardPanel {
                background-color: #09141d;
                border: 1px solid #234253;
                border-radius: 4px;
            }

            #panelHeading {
                color: #20b7e5;
                font-size: 15px;
                font-weight: bold;
                padding: 5px;
            }

            #placeholderText {
                color: #8398a6;
                padding: 5px;
            }

            #diagnosticsPanel {
                background-color: #09141d;
                border: 1px solid #234253;
                border-radius: 4px;
            }
            """
        )

        self.setCentralWidget(widget)

        # ==========================================================
        # Added dashboard structure
        # ==========================================================

        self.resize(1250, 800)

        dashboard_widget = QWidget()
        dashboard_layout = QVBoxLayout()
        dashboard_widget.setLayout(dashboard_layout)

        dashboard_layout.setContentsMargins(
            10,
            10,
            10,
            10,
        )

        dashboard_layout.setSpacing(8)

        # ----------------------------------------------------------
        # Dashboard header
        # ----------------------------------------------------------

        dashboard_header = QLabel(
            "RAVEN — Edge-Based Cognitive RF System"
        )

        dashboard_header.setObjectName(
            "dashboardHeader"
        )

        dashboard_layout.addWidget(
            dashboard_header
        )

        # ----------------------------------------------------------
        # Main dashboard area
        # ----------------------------------------------------------

        main_dashboard_layout = QHBoxLayout()
        main_dashboard_layout.setSpacing(8)

        current_application_panel = QFrame()
        current_application_panel.setObjectName(
            "dashboardPanel"
        )

        current_application_layout = QVBoxLayout()
        current_application_panel.setLayout(
            current_application_layout
        )

        current_application_layout.setContentsMargins(
            8,
            8,
            8,
            8,
        )

        current_application_layout.addWidget(
            widget
        )

        # ----------------------------------------------------------
        # Right-side placeholder panels
        # ----------------------------------------------------------

        right_panel = QWidget()
        right_layout = QVBoxLayout()
        right_panel.setLayout(right_layout)

        right_layout.setContentsMargins(
            0,
            0,
            0,
            0,
        )

        right_layout.setSpacing(8)

        detected_signals_panel = QFrame()
        detected_signals_panel.setObjectName(
            "dashboardPanel"
        )

        detected_signals_layout = QVBoxLayout()
        detected_signals_panel.setLayout(
            detected_signals_layout
        )

        detected_signals_title = QLabel(
            "DETECTED SIGNALS"
        )

        detected_signals_title.setObjectName(
            "panelHeading"
        )

        detected_signals_placeholder = QLabel(
            "Detected signal results will appear here."
        )

        detected_signals_placeholder.setObjectName(
            "placeholderText"
        )

        detected_signals_placeholder.setWordWrap(
            True
        )

        detected_signals_layout.addWidget(
            detected_signals_title
        )

        detected_signals_layout.addWidget(
            detected_signals_placeholder
        )

        detected_signals_layout.addStretch()

        inference_panel = QFrame()
        inference_panel.setObjectName(
            "dashboardPanel"
        )

        inference_layout = QVBoxLayout()
        inference_panel.setLayout(
            inference_layout
        )

        inference_title = QLabel(
            "AI INFERENCE STATUS"
        )

        inference_title.setObjectName(
            "panelHeading"
        )

        inference_placeholder = QLabel(
            "Model, confidence and inference information "
            "will appear here."
        )

        inference_placeholder.setObjectName(
            "placeholderText"
        )

        inference_placeholder.setWordWrap(
            True
        )

        inference_layout.addWidget(
            inference_title
        )

        inference_layout.addWidget(
            inference_placeholder
        )

        inference_layout.addStretch()

        right_layout.addWidget(
            detected_signals_panel
        )

        right_layout.addWidget(
            inference_panel
        )

        main_dashboard_layout.addWidget(
            current_application_panel,
            4,
        )

        main_dashboard_layout.addWidget(
            right_panel,
            2,
        )

        dashboard_layout.addLayout(
            main_dashboard_layout
        )

        # ----------------------------------------------------------
        # Bottom diagnostics placeholder
        # ----------------------------------------------------------

        diagnostics_panel = QFrame()
        diagnostics_panel.setObjectName(
            "diagnosticsPanel"
        )

        diagnostics_layout = QGridLayout()
        diagnostics_panel.setLayout(
            diagnostics_layout
        )

        diagnostics_title = QLabel(
            "DEVICE DIAGNOSTICS"
        )

        diagnostics_title.setObjectName(
            "panelHeading"
        )

        device_placeholder = QLabel(
            "Device: AIR7201-B"
        )

        cpu_placeholder = QLabel(
            "CPU: --"
        )

        gpu_placeholder = QLabel(
            "GPU: --"
        )

        memory_placeholder = QLabel(
            "Memory: --"
        )

        temperature_placeholder = QLabel(
            "Temperature: --"
        )

        diagnostics_layout.addWidget(
            diagnostics_title,
            0,
            0,
        )

        diagnostics_layout.addWidget(
            device_placeholder,
            0,
            1,
        )

        diagnostics_layout.addWidget(
            cpu_placeholder,
            0,
            2,
        )

        diagnostics_layout.addWidget(
            gpu_placeholder,
            0,
            3,
        )

        diagnostics_layout.addWidget(
            memory_placeholder,
            0,
            4,
        )

        diagnostics_layout.addWidget(
            temperature_placeholder,
            0,
            5,
        )

        dashboard_layout.addWidget(
            diagnostics_panel
        )

        self.setCentralWidget(
            dashboard_widget
        )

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
