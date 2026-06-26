"""RAVEN RF System GUI Application"""
import sys

from PyQt5.QtWidgets import (
    QApplication,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from gui.spectrum_widget import SpectrumWidget


class MainWindow(QMainWindow):

    def __init__(self):
        """Initialize the main window of the RAVEN GUI application."""
        super().__init__()

        self.setWindowTitle("RAVEN")
        self.resize(500, 400)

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

        # Add the spectrum widget to the layout
        self.spectrum_widget = SpectrumWidget()
        layout.addWidget(self.spectrum_widget)  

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
            """
        )

        self.setCentralWidget(widget)

    def start_scan(self):
        """Start the scanning process and update the status label."""
        self.status_label.setText("Status: Running")

    def stop_scan(self):
        """Stop the scanning process and update the status label."""
        self.status_label.setText("Status: Stopped")


app = QApplication(sys.argv)

window = MainWindow()
window.show()

app.exec()
