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
        super().__init__()

        self.setWindowTitle("RAVEN")
        self.resize(900, 700)
        self.setMinimumSize(200, 160)

        # Main horizontal layout containing the controls and displays.
        layout = QHBoxLayout()

        # Separate vertical layouts for the left controls and centre displays.
        control_layout = QVBoxLayout()
        display_layout = QVBoxLayout()

        title = QLabel("RAVEN RF System")
        control_layout.addWidget(title)

        control_layout.addWidget(QLabel("Centre Frequency (MHz)"))

        self.frequency_input = QLineEdit()
        self.frequency_input.setText("2400")
        control_layout.addWidget(self.frequency_input)

        control_layout.addWidget(QLabel("Sample Rate (MS/s)"))

        self.sample_rate_input = QLineEdit()
        self.sample_rate_input.setText("31.25")
        control_layout.addWidget(self.sample_rate_input)

        self.start_button = QPushButton("Start")
        self.stop_button = QPushButton("Stop")

        control_layout.addWidget(self.start_button)
        control_layout.addWidget(self.stop_button)

        self.status_label = QLabel("Status: Idle")
        control_layout.addWidget(self.status_label)

        # Keep controls positioned at the top of the left column.
        control_layout.addStretch()

        ###============================================
        # Add the spectrum widget to the display layout
        self.spectrum_widget = SpectrumWidget()
        display_layout.addWidget(self.spectrum_widget)

        # Add the spectrogram beneath the spectrum
        # self.spectrogram_widget = SpectrogramWidget()
        # display_layout.addWidget(self.spectrogram_widget)

        self.receiver = None

        self.spectrum_timer = QTimer()
        self.spectrum_timer.timeout.connect(self.update_live_spectrum)

        self.test_position = 0.0
        ###============================================

        self.start_button.clicked.connect(self.start_scan)

        self.stop_button.clicked.connect(self.stop_scan)

        # Add the control and display columns to the main layout.
        layout.addLayout(control_layout, 1)
        layout.addLayout(display_layout, 3)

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
            """
        )

        self.setCentralWidget(widget)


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
