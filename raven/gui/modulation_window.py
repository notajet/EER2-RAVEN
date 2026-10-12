"""Modulation recognition window for RAVEN."""

from __future__ import print_function

from collections import deque

import numpy as np

from PyQt5.QtCore import Qt

from PyQt5.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from matplotlib.backends.backend_qt5agg import (
    FigureCanvasQTAgg
)

from matplotlib.figure import Figure


class ModulationWindow(QMainWindow):
    """Separate window for live modulation recognition."""

    def __init__(self):

        super(
            ModulationWindow,
            self,
        ).__init__()

        self.setWindowTitle(
            "RAVEN - Modulation Recognition"
        )

        self.resize(
            1050,
            700,
        )

        # Store the most recent classifications
        self.history = deque(
            maxlen=8
        )

        self.build_ui()


    def build_ui(self):

        central_widget = QWidget()

        self.setCentralWidget(
            central_widget
        )

        main_layout = QVBoxLayout(
            central_widget
        )

        main_layout.setContentsMargins(
            14,
            14,
            14,
            14,
        )

        main_layout.setSpacing(
            12
        )

        # --------------------------------------------------
        # Window title
        # --------------------------------------------------

        title_label = QLabel(
            "MODULATION RECOGNITION"
        )

        title_label.setStyleSheet(
            """
            QLabel {
                color: #00c8ff;
                font-size: 20px;
                font-weight: bold;
            }
            """
        )

        main_layout.addWidget(
            title_label
        )

        content_layout = QHBoxLayout()

        content_layout.setSpacing(
            12
        )

        main_layout.addLayout(
            content_layout
        )

        # --------------------------------------------------
        # Left side - constellation plot
        # --------------------------------------------------

        constellation_frame = QFrame()

        constellation_frame.setFrameShape(
            QFrame.StyledPanel
        )

        constellation_layout = QVBoxLayout(
            constellation_frame
        )

        constellation_title = QLabel(
            "ISOLATED SIGNAL I/Q CONSTELLATION"
        )

        constellation_title.setStyleSheet(
            """
            QLabel {
                color: #00c8ff;
                font-size: 15px;
                font-weight: bold;
            }
            """
        )

        constellation_layout.addWidget(
            constellation_title
        )

        self.figure = Figure(
            figsize=(6, 6)
        )

        self.canvas = FigureCanvasQTAgg(
            self.figure
        )

        self.canvas.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Expanding,
        )

        self.constellation_axis = (
            self.figure.add_subplot(
                111
            )
        )

        self.setup_constellation_axis()

        constellation_layout.addWidget(
            self.canvas
        )

        content_layout.addWidget(
            constellation_frame,
            2,
        )

        # --------------------------------------------------
        # Right side
        # --------------------------------------------------

        right_layout = QVBoxLayout()

        right_layout.setSpacing(
            12
        )

        content_layout.addLayout(
            right_layout,
            1,
        )

        # --------------------------------------------------
        # Current classification panel
        # --------------------------------------------------

        classification_frame = QFrame()

        classification_frame.setFrameShape(
            QFrame.StyledPanel
        )

        classification_layout = QVBoxLayout(
            classification_frame
        )

        classification_title = QLabel(
            "CURRENT CLASSIFICATION"
        )

        classification_title.setStyleSheet(
            """
            QLabel {
                color: #00c8ff;
                font-size: 15px;
                font-weight: bold;
            }
            """
        )

        classification_layout.addWidget(
            classification_title
        )

        self.modulation_label = QLabel(
            "WAITING"
        )

        self.modulation_label.setAlignment(
            Qt.AlignCenter
        )

        self.modulation_label.setStyleSheet(
            """
            QLabel {
                color: #ffffff;
                font-size: 32px;
                font-weight: bold;
                padding: 18px;
            }
            """
        )

        classification_layout.addWidget(
            self.modulation_label
        )

        self.confidence_label = QLabel(
            "Confidence: --"
        )

        self.signal_label = QLabel(
            "Signal: --"
        )

        self.frequency_label = QLabel(
            "Centre Frequency: --"
        )

        self.bandwidth_label = QLabel(
            "Bandwidth: --"
        )

        self.detector_confidence_label = QLabel(
            "Detector Confidence: --"
        )

        self.model_label = QLabel(
            "Model: Modulation CNN"
        )

        self.input_label = QLabel(
            "Input: 1024 isolated complex I/Q samples"
        )

        self.status_label = QLabel(
            "Status: Waiting"
        )

        information_labels = [
            self.confidence_label,
            self.signal_label,
            self.frequency_label,
            self.bandwidth_label,
            self.detector_confidence_label,
            self.model_label,
            self.input_label,
            self.status_label,
        ]

        for label in information_labels:

            label.setStyleSheet(
                """
                QLabel {
                    color: #b8c7d1;
                    font-size: 13px;
                    padding: 4px;
                }
                """
            )

            label.setWordWrap(
                True
            )

            classification_layout.addWidget(
                label
            )

        right_layout.addWidget(
            classification_frame
        )

        # --------------------------------------------------
        # Recent classifications
        # --------------------------------------------------

        history_frame = QFrame()

        history_frame.setFrameShape(
            QFrame.StyledPanel
        )

        history_layout = QVBoxLayout(
            history_frame
        )

        history_title = QLabel(
            "RECENT CLASSIFICATIONS"
        )

        history_title.setStyleSheet(
            """
            QLabel {
                color: #00c8ff;
                font-size: 15px;
                font-weight: bold;
            }
            """
        )

        history_layout.addWidget(
            history_title
        )

        self.history_label = QLabel(
            "No classifications yet"
        )

        self.history_label.setAlignment(
            Qt.AlignTop
        )

        self.history_label.setStyleSheet(
            """
            QLabel {
                color: #b8c7d1;
                font-family: monospace;
                font-size: 13px;
                padding: 6px;
            }
            """
        )

        history_layout.addWidget(
            self.history_label
        )

        right_layout.addWidget(
            history_frame
        )

        right_layout.addStretch()

        # --------------------------------------------------
        # Supported classes
        # --------------------------------------------------

        supported_label = QLabel(
            "Supported: BPSK | QPSK | 8PSK | 16QAM | 64QAM | UNKNOWN"
        )

        supported_label.setAlignment(
            Qt.AlignCenter
        )

        supported_label.setStyleSheet(
            """
            QLabel {
                color: #71838f;
                font-size: 12px;
                padding: 5px;
            }
            """
        )

        main_layout.addWidget(
            supported_label
        )

        # --------------------------------------------------
        # General window styling
        # --------------------------------------------------

        self.setStyleSheet(
            """
            QMainWindow {
                background-color: #061018;
            }

            QWidget {
                background-color: #061018;
            }

            QFrame {
                background-color: #081721;
                border: 1px solid #0a6d88;
                border-radius: 4px;
            }
            """
        )


    def setup_constellation_axis(self):

        self.constellation_axis.clear()

        self.constellation_axis.set_title(
            "Isolated 1024-Sample I/Q Block"
        )

        self.constellation_axis.set_xlabel(
            "In-Phase (I)"
        )

        self.constellation_axis.set_ylabel(
            "Quadrature (Q)"
        )

        self.constellation_axis.grid(
            True,
            alpha=0.25,
        )

        self.constellation_axis.axhline(
            0.0,
            linewidth=0.8,
            alpha=0.5,
        )

        self.constellation_axis.axvline(
            0.0,
            linewidth=0.8,
            alpha=0.5,
        )

        self.constellation_axis.set_aspect(
            "equal",
            adjustable="box",
        )


    def update_result(
        self,
        result,
    ):
        """Update modulation information from an inference result."""

        if result is None:
            return

        modulation = result.get(
            "modulation",
            "UNKNOWN",
        )

        confidence = result.get(
            "confidence",
            0.0,
        )

        signal_class = result.get(
            "signal_class",
            "--",
        )

        centre_frequency_mhz = (
            result.get(
                "centre_frequency_mhz"
            )
        )

        bandwidth_mhz = result.get(
            "bandwidth_mhz"
        )

        detector_confidence = (
            result.get(
                "detector_confidence"
            )
        )

        # --------------------------------------------------
        # Update modulation result
        # --------------------------------------------------

        self.modulation_label.setText(
            modulation
        )

        self.confidence_label.setText(
            "Confidence: {:.1f}%".format(
                confidence * 100.0
            )
        )

        self.signal_label.setText(
            "Signal: {}".format(
                signal_class
            )
        )

        if centre_frequency_mhz is not None:

            self.frequency_label.setText(
                "Centre Frequency: {:.1f} MHz".format(
                    centre_frequency_mhz
                )
            )

        else:

            self.frequency_label.setText(
                "Centre Frequency: --"
            )

        if bandwidth_mhz is not None:

            self.bandwidth_label.setText(
                "Bandwidth: {:.1f} MHz".format(
                    bandwidth_mhz
                )
            )

        else:

            self.bandwidth_label.setText(
                "Bandwidth: --"
            )

        if detector_confidence is not None:

            self.detector_confidence_label.setText(
                "Detector Confidence: {:.0%}".format(
                    detector_confidence
                )
            )

        else:

            self.detector_confidence_label.setText(
                "Detector Confidence: --"
            )

        self.status_label.setText(
            "Status: Active"
        )

        # --------------------------------------------------
        # Add newest result to history
        # --------------------------------------------------

        self.history.appendleft(
            (
                modulation,
                confidence,
            )
        )

        history_lines = []

        for (
            history_modulation,
            history_confidence,
        ) in self.history:

            history_lines.append(
                "{:<10} {:>6.1f}%".format(
                    history_modulation,
                    history_confidence * 100.0,
                )
            )

        self.history_label.setText(
            "\n".join(
                history_lines
            )
        )

        # --------------------------------------------------
        # Update isolated I/Q constellation
        # --------------------------------------------------

        iq_samples = result.get(
            "iq_samples"
        )

        if iq_samples is not None:

            self.update_constellation(
                iq_samples
            )


    def update_constellation(
        self,
        samples,
    ):
        """Update the constellation plot using complex I/Q samples."""

        samples = np.asarray(
            samples,
            dtype=np.complex64,
        )

        if len(samples) == 0:
            return

        self.setup_constellation_axis()

        # Remove DC offset
        samples = (
            samples
            - np.mean(
                samples
            )
        )

        # Normalise average signal power
        power = np.mean(
            np.abs(
                samples
            ) ** 2
        )

        if power > 0:

            samples = (
                samples
                / np.sqrt(
                    power
                )
            )

        self.constellation_axis.scatter(
            samples.real,
            samples.imag,
            s=8,
            alpha=0.45,
        )

        maximum_value = max(
            np.max(
                np.abs(
                    samples.real
                )
            ),

            np.max(
                np.abs(
                    samples.imag
                )
            ),

            1.5,
        )

        plot_limit = (
            maximum_value
            * 1.10
        )

        self.constellation_axis.set_xlim(
            -plot_limit,
            plot_limit,
        )

        self.constellation_axis.set_ylim(
            -plot_limit,
            plot_limit,
        )

        self.canvas.draw_idle()