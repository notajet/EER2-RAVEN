"""AI inference and detected-signal display panels for RAVEN GUI"""

from PyQt5.QtWidgets import (
    QFrame,
    QLabel,
    QVBoxLayout,
    QWidget,
)


class InferencePanel(QWidget):
    """Display detected signals and AI inference information."""

    def __init__(self, parent=None):
        """Initialize the inference panel."""
        super().__init__(parent)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        #####
        # Detected signals panel
        #####
        self.detected_signals_frame = QFrame()
        self.detected_signals_frame.setObjectName(
            "panelFrame"
        )

        detected_signals_layout = QVBoxLayout(
            self.detected_signals_frame
        )

        detected_signals_layout.setContentsMargins(
            12,
            12,
            12,
            12,
        )

        detected_signals_heading = QLabel(
            "Detected Signals"
        )

        detected_signals_heading.setObjectName(
            "panelHeading"
        )

        detected_signals_layout.addWidget(
            detected_signals_heading
        )

        self.detected_signals_label = QLabel(
            "No signals detected."
        )

        self.detected_signals_label.setObjectName(
            "placeholderLabel"
        )

        self.detected_signals_label.setWordWrap(
            True
        )

        detected_signals_layout.addWidget(
            self.detected_signals_label
        )

        detected_signals_layout.addStretch()

        layout.addWidget(
            self.detected_signals_frame,
            1,
        )

        #####
        # AI inference status panel
        #####
        self.inference_status_frame = QFrame()
        self.inference_status_frame.setObjectName(
            "panelFrame"
        )

        inference_status_layout = QVBoxLayout(
            self.inference_status_frame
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
            "Mode: Local TensorRT"
        )

        self.inference_model_label = QLabel(
            "Model: RAVEN RF Detector (YOLO11n v3)"
        )

        self.inference_state_label = QLabel(
            "Inference: Idle"
        )

        self.inference_confidence_label = QLabel(
            "Highest Confidence: --"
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

            label.setObjectName(
                "informationText"
            )

            label.setWordWrap(
                True
            )

            inference_status_layout.addWidget(
                label
            )

        inference_status_layout.addStretch()

        layout.addWidget(
            self.inference_status_frame,
            1,
        )


    def set_status(self, status):
        """Update the displayed inference state."""

        status_text = {
            "idle": "Inference: Idle",
            "waiting": "Inference: Waiting for spectrogram",
            "analysing": "Inference: Analysing",
            "complete": "Inference: Complete",
            "error": "Inference: Error",
        }

        self.inference_state_label.setText(
            status_text.get(
                status,
                "Inference: Unknown",
            )
        )


    def update_detections(
        self,
        predictions,
        start_frequency_mhz,
        stop_frequency_mhz,
        image_width,
        confidence_threshold=0.50,
    ):
        """Display detections and return their calculated RF information."""

        highest_confidence = 0.0

        detection_lines = []

        processed_detections = []

        frequency_span_mhz = (
            stop_frequency_mhz
            - start_frequency_mhz
        )

        for prediction in predictions:

            confidence = float(
                prediction.get(
                    "confidence",
                    0.0,
                )
            )

            if confidence < confidence_threshold:
                continue

            if confidence > highest_confidence:
                highest_confidence = confidence

            # Convert YOLO image position into RF frequency
            centre_frequency_mhz = (
                start_frequency_mhz
                + (
                    float(
                        prediction["x"]
                    )
                    / image_width
                )
                * frequency_span_mhz
            )

            # Convert YOLO bounding-box width into RF bandwidth
            bandwidth_mhz = (
                float(
                    prediction["width"]
                )
                / image_width
                * frequency_span_mhz
            )

            class_name = prediction.get(
                "class",
                "Signal",
            )

            # Store calculated RF information so it can
            # also be used for modulation recognition.
            processed_detections.append(
                {
                    "signal_class": class_name,

                    "centre_frequency_mhz": (
                        centre_frequency_mhz
                    ),

                    "bandwidth_mhz": (
                        bandwidth_mhz
                    ),

                    "detector_confidence": (
                        confidence
                    ),
                }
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

        visible_detections = len(
            processed_detections
        )

        if detection_lines:

            self.detected_signals_label.setText(
                "\n\n".join(
                    detection_lines
                )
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
                "Highest Confidence: {:.0%}".format(
                    highest_confidence
                )
            )

        else:

            self.inference_confidence_label.setText(
                "Highest Confidence: --"
            )

        return processed_detections


    def reset(self):
        """Reset all AI inference display information."""

        self.detected_signals_label.setText(
            "No signals detected."
        )

        self.inference_state_label.setText(
            "Inference: Idle"
        )

        self.inference_confidence_label.setText(
            "Highest Confidence: --"
        )

        self.inference_count_label.setText(
            "Detections: 0"
        )