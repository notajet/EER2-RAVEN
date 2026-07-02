"""Spectrum display widget for the RAVEN GUI application."""

import numpy as np

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure


class SpectrumWidget(FigureCanvasQTAgg):
    """A widget for displaying the RF spectrum."""

    def __init__(self, parent=None):
        """Initialize the spectrum widget."""
        self.figure = Figure(
            figsize=(7, 4),
            facecolor="#05090d",
            edgecolor="#fff0f0",
        )

        super().__init__(self.figure)

        self.setParent(parent)

        self.axis = self.figure.add_subplot(111)
        self.axis.set_facecolor("#05090d")

        self.axis.set_xlabel(
            "Frequency (MHz)",
            color="#fff0f0",
        )

        self.axis.set_ylabel(
            "PSD (dBFS/Hz)",
            color="#fff0f0",
        )

        self.axis.set_title(
            "Live RF Spectrum",
            color="#20b7e5",
        )

        self.axis.tick_params(
            colors="#fff0f0"
        )

        self.axis.grid(
            True,
            color="#212121",
            alpha=0.3,
        )

        for spine in self.axis.spines.values():
            spine.set_edgecolor("#1fa8d1")

        self.frequency_data = np.linspace(
            2350,
            2450,
            1000,
        )

        self.power_data = np.full(
            1000,
            -150.0,
        )

        self.spectrum_line, = self.axis.plot(
            self.frequency_data,
            self.power_data,
            color="#1fa8d1",
            linewidth=1.0,
        )

        self.axis.set_ylim(-200, -100)

        self.detection_spans = []
        self.detection_labels = []

        self.figure.tight_layout()

    def update_spectrum(
        self,
        frequency_data,
        power_data,
    ):
        """Update the displayed spectrum values."""
        self.frequency_data = frequency_data
        self.power_data = power_data

        self.spectrum_line.set_xdata(
            frequency_data
        )

        self.spectrum_line.set_ydata(
            power_data
        )

        self.axis.set_xlim(
            frequency_data.min(),
            frequency_data.max(),
        )

        self.draw_idle()

    def clear_detections(self):
        """Remove all existing detection overlays."""
        for span in self.detection_spans:
            span.remove()

        for label in self.detection_labels:
            label.remove()

        self.detection_spans = []
        self.detection_labels = []

    def set_detections(
        self,
        predictions,
        start_frequency_mhz,
        stop_frequency_mhz,
        image_width,
        confidence_threshold=0.50,
    ):
        """Display AI detections on the frequency spectrum."""
        self.clear_detections()

        frequency_span_mhz = (
            stop_frequency_mhz
            - start_frequency_mhz
        )

        visible_predictions = []

        for prediction in predictions:
            confidence = float(
                prediction.get(
                    "confidence",
                    0.0,
                )
            )

            if confidence < confidence_threshold:
                continue

            centre_x = float(
                prediction["x"]
            )

            box_width = float(
                prediction["width"]
            )

            centre_frequency_mhz = (
                start_frequency_mhz
                + centre_x
                / image_width
                * frequency_span_mhz
            )

            bandwidth_mhz = (
                box_width
                / image_width
                * frequency_span_mhz
            )

            lower_frequency_mhz = (
                centre_frequency_mhz
                - bandwidth_mhz / 2.0
            )

            upper_frequency_mhz = (
                centre_frequency_mhz
                + bandwidth_mhz / 2.0
            )

            visible_predictions.append(
                {
                    "class": prediction.get(
                        "class",
                        "Signal",
                    ),
                    "confidence": confidence,
                    "centre_frequency_mhz":
                        centre_frequency_mhz,
                    "bandwidth_mhz":
                        bandwidth_mhz,
                    "lower_frequency_mhz":
                        lower_frequency_mhz,
                    "upper_frequency_mhz":
                        upper_frequency_mhz,
                }
            )

        visible_predictions.sort(
            key=lambda item: item["confidence"],
            reverse=True,
        )

        y_min, y_max = self.axis.get_ylim()
        label_height = y_max - 5.0

        for index, detection in enumerate(
            visible_predictions
        ):
            span = self.axis.axvspan(
                detection["lower_frequency_mhz"],
                detection["upper_frequency_mhz"],
                alpha=0.22,
                color="#39ff88",
                edgecolor="#39ff88",
                linewidth=1.5,
            )

            label_y = (
                label_height
                - index * 7.0
            )

            label_text = (
                "{} {:.0%}\n"
                "{:.1f} MHz, BW {:.1f} MHz"
            ).format(
                detection["class"],
                detection["confidence"],
                detection["centre_frequency_mhz"],
                detection["bandwidth_mhz"],
            )

            label = self.axis.text(
                detection["centre_frequency_mhz"],
                label_y,
                label_text,
                horizontalalignment="center",
                verticalalignment="top",
                color="#39ff88",
                fontsize=8,
                bbox={
                    "facecolor": "#05090d",
                    "edgecolor": "#39ff88",
                    "alpha": 0.85,
                    "pad": 3,
                },
            )

            self.detection_spans.append(span)
            self.detection_labels.append(label)

        self.draw_idle()

    def get_model_input(self, power_data):
        """Return one normalized spectrum frame for AI testing."""
        minimum_power = np.percentile(
            power_data,
            5,
        )

        maximum_power = np.percentile(
            power_data,
            99,
        )

        if maximum_power <= minimum_power:
            return None

        normalised_data = np.clip(
            power_data,
            minimum_power,
            maximum_power,
        )

        normalised_data = (
            normalised_data - minimum_power
        ) / (
            maximum_power - minimum_power
        )

        normalised_data = normalised_data.astype(
            np.float32
        )

        return normalised_data[
            np.newaxis,
            np.newaxis,
            :,
        ]