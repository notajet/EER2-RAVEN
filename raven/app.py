"""RAVEN RF System GUI Application"""

"Currently about 30% through the development of the RAVEN GUI application. This is a work in progress and is not yet complete."

import sys
import numpy as np
from PyQt5.QtCore import QThread, QTimer, pyqtSignal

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
from inference.spectrogram_buffer import SpectrogramBuffer
from gui.spectrogram_widget import SpectrogramWidget
from inference.roboflow_worker import RoboflowWorker


class MainWindow(QMainWindow):
    """Main window for the RAVEN GUI application."""

    # Send spectrogram images to the Roboflow worker thread
    request_inference = pyqtSignal(object)

    def __init__(self):
        """Initialize the main window of the RAVEN GUI application."""
        super().__init__()

        self.setWindowTitle("RAVEN")
        self.resize(1450, 850)
        self.setMinimumSize(1000, 650)

        ###============================================
        # Main application layout
        layout = QVBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        title_frame = QFrame()
        title_frame.setObjectName("titleFrame")

        title_layout = QHBoxLayout(title_frame)
        title_layout.setContentsMargins(16, 10, 16, 10)

        title = QLabel(
            "RAVEN — Edge-Based Cognitive RF System"
        )
        title.setObjectName("mainTitle")
        title_layout.addWidget(title)

        device_title = QLabel("Deepwave AIR7201-B")
        device_title.setObjectName("deviceTitle")
        title_layout.addWidget(device_title)

        title_layout.addStretch()

        layout.addWidget(title_frame)

        content_layout = QHBoxLayout()
        content_layout.setSpacing(8)
        ###============================================

        ###============================================
        # Left-side scan controls
        controls_frame = QFrame()
        controls_frame.setObjectName("panelFrame")
        controls_frame.setMaximumWidth(290)

        controls_layout = QVBoxLayout(controls_frame)
        controls_layout.setContentsMargins(14, 14, 14, 14)
        controls_layout.setSpacing(8)

        controls_heading = QLabel("SCAN CONTROL")
        controls_heading.setObjectName("panelHeading")
        controls_layout.addWidget(controls_heading)

        controls_layout.addWidget(
            QLabel("Centre Frequency (MHz)")
        )

        self.frequency_input = QLineEdit()
        self.frequency_input.setText("2442")
        controls_layout.addWidget(self.frequency_input)

        controls_layout.addWidget(
            QLabel("Sample Rate (MS/s)")
        )

        self.sample_rate_input = QLineEdit()
        self.sample_rate_input.setText("100")
        controls_layout.addWidget(self.sample_rate_input)

        self.start_button = QPushButton("Start")
        self.stop_button = QPushButton("Stop")

        controls_layout.addWidget(self.start_button)
        controls_layout.addWidget(self.stop_button)

        self.status_label = QLabel("Status: Idle")
        self.status_label.setObjectName("statusLabel")
        self.status_label.setWordWrap(True)
        controls_layout.addWidget(self.status_label)

        controls_layout.addStretch()

        content_layout.addWidget(controls_frame)
        ###============================================

        ###============================================
        # Add the spectrum widget to the layout
        display_frame = QFrame()
        display_frame.setObjectName("panelFrame")

        display_layout = QVBoxLayout(display_frame)
        display_layout.setContentsMargins(8, 8, 8, 8)
        display_layout.setSpacing(4)

        self.spectrum_widget = SpectrumWidget()
        display_layout.addWidget(
            self.spectrum_widget,
            1,
        )

        self.spectrogram_widget = SpectrogramWidget()
        display_layout.addWidget(
            self.spectrogram_widget,
            1,
        )

        content_layout.addWidget(
            display_frame,
            1,
        )

        self.receiver = None

        self.spectrogram_buffer = SpectrogramBuffer(
            history_size=256,
            frequency_bins=512,
        )

        self.spectrum_timer = QTimer()
        self.spectrum_timer.timeout.connect(self.update_live_spectrum)

        self.test_position = 0.0
        ###============================================

        ###============================================
        # Right-side detection and AI status panels
        information_layout = QVBoxLayout()
        information_layout.setSpacing(8)

        detected_signals_frame = QFrame()
        detected_signals_frame.setObjectName("panelFrame")

        detected_signals_layout = QVBoxLayout(
            detected_signals_frame
        )
        detected_signals_layout.setContentsMargins(
            12,
            12,
            12,
            12,
        )

        detected_signals_heading = QLabel(
            "DETECTED SIGNALS"
        )
        detected_signals_heading.setObjectName(
            "panelHeading"
        )
        detected_signals_layout.addWidget(
            detected_signals_heading
        )

        self.detected_signals_label = QLabel(
            "Detected signal results will appear here."
        )
        self.detected_signals_label.setObjectName(
            "placeholderText"
        )
        self.detected_signals_label.setWordWrap(True)
        self.detected_signals_label.setAlignment(
            self.detected_signals_label.alignment()
        )

        detected_signals_layout.addWidget(
            self.detected_signals_label
        )
        detected_signals_layout.addStretch()

        information_layout.addWidget(
            detected_signals_frame,
            1,
        )

        inference_status_frame = QFrame()
        inference_status_frame.setObjectName("panelFrame")

        inference_status_layout = QVBoxLayout(
            inference_status_frame
        )
        inference_status_layout.setContentsMargins(
            12,
            12,
            12,
            12,
        )

        inference_status_heading = QLabel(
            "AI INFERENCE STATUS"
        )
        inference_status_heading.setObjectName(
            "panelHeading"
        )
        inference_status_layout.addWidget(
            inference_status_heading
        )

        self.inference_mode_label = QLabel(
            "Mode: Hosted Roboflow"
        )
        self.inference_model_label = QLabel(
            "Model: RAVEN RF Detector"
        )
        self.inference_state_label = QLabel(
            "Inference: Idle"
        )
        self.inference_confidence_label = QLabel(
            "Highest confidence: --"
        )
        self.inference_count_label = QLabel(
            "Detections: 0"
        )

        inference_labels = [
            self.inference_mode_label,
            self.inference_model_label,
            self.inference_state_label,
            self.inference_confidence_label,
            self.inference_count_label,
        ]

        for label in inference_labels:
            label.setObjectName("informationText")
            label.setWordWrap(True)
            inference_status_layout.addWidget(label)

        inference_status_layout.addStretch()

        information_layout.addWidget(
            inference_status_frame,
            1,
        )

        information_widget = QWidget()
        information_widget.setLayout(information_layout)
        information_widget.setMinimumWidth(300)
        information_widget.setMaximumWidth(390)

        content_layout.addWidget(information_widget)

        layout.addLayout(
            content_layout,
            1,
        )
        ###============================================

        ###============================================
        # Device diagnostics placeholder panel
        diagnostics_frame = QFrame()
        diagnostics_frame.setObjectName("diagnosticsFrame")

        diagnostics_layout = QHBoxLayout(
            diagnostics_frame
        )
        diagnostics_layout.setContentsMargins(
            14,
            8,
            14,
            8,
        )
        diagnostics_layout.setSpacing(18)

        diagnostics_heading = QLabel(
            "DEVICE DIAGNOSTICS"
        )
        diagnostics_heading.setObjectName(
            "panelHeading"
        )

        self.device_diagnostic_label = QLabel(
            "Device: AIR7201-B"
        )
        self.cpu_diagnostic_label = QLabel(
            "CPU: --"
        )
        self.gpu_diagnostic_label = QLabel(
            "GPU: --"
        )
        self.memory_diagnostic_label = QLabel(
            "Memory: --"
        )
        self.temperature_diagnostic_label = QLabel(
            "Temperature: --"
        )

        diagnostics_layout.addWidget(
            diagnostics_heading
        )
        diagnostics_layout.addWidget(
            self.device_diagnostic_label
        )
        diagnostics_layout.addWidget(
            self.cpu_diagnostic_label
        )
        diagnostics_layout.addWidget(
            self.gpu_diagnostic_label
        )
        diagnostics_layout.addWidget(
            self.memory_diagnostic_label
        )
        diagnostics_layout.addWidget(
            self.temperature_diagnostic_label
        )
        diagnostics_layout.addStretch()

        layout.addWidget(diagnostics_frame)
        ###============================================

        ###============================================
        # Set up background Roboflow inference
        self.latest_model_image = None
        self.latest_frequency_range = None
        self.inference_busy = False

        self.inference_timer = QTimer()
        self.inference_timer.setInterval(3000)
        self.inference_timer.timeout.connect(
            self.request_model_inference
        )

        self.inference_thread = QThread()
        self.inference_worker = RoboflowWorker()

        self.inference_worker.moveToThread(
            self.inference_thread
        )

        self.request_inference.connect(
            self.inference_worker.run_inference
        )

        self.inference_worker.detections_ready.connect(
            self.handle_detections
        )

        self.inference_worker.inference_started.connect(
            self.handle_inference_started
        )

        self.inference_worker.inference_finished.connect(
            self.handle_inference_finished
        )

        self.inference_worker.inference_error.connect(
            self.handle_inference_error
        )

        self.inference_thread.start()
        ###============================================

        self.start_button.clicked.connect(self.start_scan)

        self.stop_button.clicked.connect(self.stop_scan)

        self.frequency_input.returnPressed.connect(self.apply_settings)
        self.sample_rate_input.returnPressed.connect(self.apply_settings)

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

            #titleFrame {
                background-color: #091721;
                border: 1px solid #17445a;
                border-radius: 4px;
            }

            #mainTitle {
                color: #d9edf5;
                font-size: 22px;
                font-weight: bold;
            }

            #deviceTitle {
                color: #8fa8b5;
                font-size: 14px;
                padding-left: 14px;
            }

            #panelFrame {
                background-color: #071018;
                border: 1px solid #17445a;
                border-radius: 5px;
            }

            #diagnosticsFrame {
                background-color: #071018;
                border: 1px solid #17445a;
                border-radius: 5px;
            }

            #panelHeading {
                color: #20b7e5;
                font-size: 15px;
                font-weight: bold;
                padding: 3px;
            }

            #statusLabel {
                color: #d9edf5;
                padding-top: 5px;
            }

            #placeholderText {
                color: #718896;
                background-color: #050b10;
                border-top: 1px solid #112b38;
                padding: 9px;
            }

            #informationText {
                color: #b7c9d3;
                background-color: #09141c;
                border: 1px solid #112b38;
                border-radius: 3px;
                padding: 8px;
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
        self.spectrum_widget.update_spectrum(frequency_data, power_data)

        self.test_position += 0.1


    def update_live_spectrum(self):
        """Read and display one live PSD frame from the receiver."""
        if self.receiver is None:
            return

        frequency_data, power_data = self.receiver.get_spectrum()

        if frequency_data is None or power_data is None:
            return

        self.spectrum_widget.update_spectrum(frequency_data, power_data)

        self.spectrogram_widget.update_spectrogram(frequency_data, power_data)

        self.spectrogram_buffer.create_frame(
            power_data
        )

        model_input = self.spectrogram_buffer.get_model_input()

        # if model_input is not None:
        #     print(
        #         "AI spectrogram shape:",
        #         model_input.shape,
        #         "Range:",
        #         model_input.min(),
        #         model_input.max(),
        #     )

        ###============================================
        # Store the latest spectrogram image for Roboflow inference
        self.latest_model_image = (
            self.spectrogram_buffer.get_model_image()
        )

        self.latest_frequency_range = (
            float(frequency_data.min()),
            float(frequency_data.max()),
        )
        ###============================================


    def request_model_inference(self):
        """Send the latest spectrogram image to Roboflow."""
        if self.inference_busy:
            return

        if self.latest_model_image is None:
            return

        if self.latest_frequency_range is None:
            return

        if not self.spectrogram_buffer.is_ready():
            return

        request = {
            "image": self.latest_model_image.copy(),
            "start_frequency_mhz": self.latest_frequency_range[0],
            "stop_frequency_mhz": self.latest_frequency_range[1],
        }

        self.inference_busy = True
        self.request_inference.emit(request)


    def handle_detections(self, result):
        """Show Roboflow detections on the RF spectrum."""
        predictions = result["predictions"]

        self.spectrum_widget.set_detections(
            predictions=predictions,
            start_frequency_mhz=result["start_frequency_mhz"],
            stop_frequency_mhz=result["stop_frequency_mhz"],
            image_width=result["image_width"],
            confidence_threshold=0.50,
        )

        visible_detections = 0
        highest_confidence = 0.0
        detection_lines = []

        frequency_span_mhz = (
            result["stop_frequency_mhz"]
            - result["start_frequency_mhz"]
        )

        for prediction in predictions:
            confidence = float(
                prediction.get("confidence", 0.0)
            )

            if confidence >= 0.50:
                visible_detections += 1

                if confidence > highest_confidence:
                    highest_confidence = confidence

                centre_frequency_mhz = (
                    result["start_frequency_mhz"]
                    + (
                        float(prediction["x"])
                        / result["image_width"]
                    )
                    * frequency_span_mhz
                )

                bandwidth_mhz = (
                    float(prediction["width"])
                    / result["image_width"]
                    * frequency_span_mhz
                )

                class_name = prediction.get(
                    "class",
                    "Signal",
                )

                detection_lines.append(
                    "{}\n"
                    "  {:.1f} MHz | BW {:.1f} MHz | {:.0%}".format(
                        class_name,
                        centre_frequency_mhz,
                        bandwidth_mhz,
                        confidence,
                    )
                )

        if detection_lines:
            self.detected_signals_label.setText(
                "\n\n".join(detection_lines)
            )
        else:
            self.detected_signals_label.setText(
                "No signals above the confidence threshold."
            )

        self.inference_state_label.setText(
            "Inference: Complete"
        )

        self.inference_count_label.setText(
            "Detections: {}".format(
                visible_detections
            )
        )

        if visible_detections > 0:
            self.inference_confidence_label.setText(
                "Highest confidence: {:.0%}".format(
                    highest_confidence
                )
            )
        else:
            self.inference_confidence_label.setText(
                "Highest confidence: --"
            )

        self.status_label.setText(
            "Status: Receiving | AI detections: {}".format(
                visible_detections
            )
        )


    def handle_inference_started(self):
        """Update the status while Roboflow inference is running."""
        self.status_label.setText(
            "Status: Receiving | AI analysing"
        )

        self.inference_state_label.setText(
            "Inference: Analysing"
        )


    def handle_inference_finished(self):
        """Allow the next Roboflow inference request."""
        self.inference_busy = False


    def handle_inference_error(self, error):
        """Display a Roboflow inference error."""
        self.inference_busy = False

        self.status_label.setText(
            "Status: Receiving | AI error"
        )

        self.inference_state_label.setText(
            "Inference: Error"
        )

        print("Roboflow inference error:", error)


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
            self.spectrum_timer.start(100)  # Update the spectrum every 500 ms

            # Run AI inference every three seconds
            self.inference_timer.start()

            self.status_label.setText("Status: Receiving")

            self.inference_state_label.setText(
                "Inference: Waiting for spectrogram"
            )

        except Exception as error:
            self.status_label.setText("Status: Receiver error")
            print("Receiver error:", error)


    def stop_scan(self):
        """Stop the scanning process and update the status label. Stop the AIR7201-B receiver."""
        self.spectrum_timer.stop()

        # Stop automatic Roboflow inference
        self.inference_timer.stop()

        if self.receiver is not None:
            self.receiver.stop()
            self.receiver = None

        self.latest_model_image = None
        self.latest_frequency_range = None
        self.inference_busy = False

        self.spectrum_widget.clear_detections()

        self.detected_signals_label.setText(
            "Detected signal results will appear here."
        )

        self.inference_state_label.setText(
            "Inference: Idle"
        )

        self.inference_confidence_label.setText(
            "Highest confidence: --"
        )

        self.inference_count_label.setText(
            "Detections: 0"
        )

        self.status_label.setText("Status: Stopped")


    def apply_settings(self):
        """Apply updated frequency and sample-rate settings."""
        try:
            centre_frequency = float(self.frequency_input.text()) * 1e6
            sample_rate = float(self.sample_rate_input.text()) * 1e6

        except ValueError:
            self.status_label.setText("Status: Invalid settings")
            return

        if sample_rate > 100e6:
            self.status_label.setText("Status: Maximum sample rate is 100 MS/s")
            return

        was_running = self.receiver is not None

        if was_running:
            self.stop_scan()
            self.start_scan()
        else:
            self.status_label.setText("Status: Settings updated")


    def closeEvent(self, event):
        """Stop the receiver and inference thread when closing the GUI."""
        self.stop_scan()

        self.inference_thread.quit()
        self.inference_thread.wait(3000)

        event.accept()


app = QApplication(sys.argv)

window = MainWindow()
window.show()

app.exec()