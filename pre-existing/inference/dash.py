#!/usr/bin/env python3

"""Initial RAVEN desktop application skeleton."""

import sys

from PyQt5.QtCore import Qt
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

        self._build_interface()

    def _build_interface(self):
        central_widget = QWidget()
        main_layout = QHBoxLayout(central_widget)

        # Left-side controls
        control_panel = QWidget()
        control_panel.setMaximumWidth(300)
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
        control_layout.addStretch()

        # Spectrum placeholder
        display_panel = QWidget()
        display_layout = QVBoxLayout(display_panel)

        display_heading = QLabel("LIVE RF SPECTRUM")
        display_heading.setObjectName("panelHeading")
        display_layout.addWidget(display_heading)

        self.spectrum_placeholder = QLabel(
            "Spectrum display placeholder\n\n"
            "Live PyQtGraph output will be added after the GUI "
            "environment is confirmed."
        )
        self.spectrum_placeholder.setAlignment(Qt.AlignCenter)
        self.spectrum_placeholder.setObjectName("spectrumPlaceholder")

        display_layout.addWidget(self.spectrum_placeholder)

        main_layout.addWidget(control_panel)
        main_layout.addWidget(display_panel, 1)

        self.setCentralWidget(central_widget)

        status_bar = QStatusBar()
        status_bar.showMessage("AIR7201-B | Status: Idle")
        self.setStatusBar(status_bar)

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
                padding: 8px;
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

            #spectrumPlaceholder {
                background-color: #0a1118;
                border: 1px solid #344654;
                color: #8295a5;
                font-size: 16px;
            }
            """
        )

    def start_scan(self):
        self.statusBar().showMessage("AIR7201-B | Status: Scan requested")

    def stop_scan(self):
        self.statusBar().showMessage("AIR7201-B | Status: Stopped")


def main():
    app = QApplication(sys.argv)
    window = RavenMainWindow()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())