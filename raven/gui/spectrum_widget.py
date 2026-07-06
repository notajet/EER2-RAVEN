"""Spectrum display widget for the Raven GUI Application."""

import numpy as np

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure

class SpectrumWidget(FigureCanvasQTAgg):
    """A QWidget for displaying the spectrum."""

    def __init__(self, parent=None):
        """Initialize the SpectrumWidget with a matplotlib figure and axis."""
        self.figure = Figure(
           figsize=(7,4),
           facecolor="#05090d",
           edgecolor="#fff0f0"
        )

        self.figure.subplots_adjust(
            left=0.12,
            right=0.98,
            top=0.90,
            bottom=0.18,
        )
        
        super().__init__(self.figure) # Initialize the FigureCanvasQTAgg with the figure

        # Set the features of the plot
        self.setParent(parent) # Set the parent of the widget
        self.axis = self.figure.add_subplot(111) # Add a subplot to the figure
        self.axis.set_facecolor("#05090d") # Set the background color of the axis
        self.axis.set_xlabel("Frequency (MHz)", color="#fff0f0") # Set the x-axis label
        self.axis.set_ylabel("PSD (dBFS/Hz)", color="#fff0f0") # Set the y-axis label
        self.axis.set_title("Live RF Spectrum", color="#20b7e5") # Set the title of the plot
        self.axis.tick_params(colors="#fff0f0") # Set the color of the tick labels
        self.axis.grid(True, color="#212121", alpha=0.3) # Enable grid with specified color and transparency

        for spine in self.axis.spines.values(): # Set the color of the spines (borders) of the plot
           spine.set_edgecolor("#1fa8d1")

        # set the initial data for the spectrum plot
        self.frequency_data = np.linspace(2350, 2450, 1000) # Initialize frequency data for the x-axis
        self.power_data = np.full(1000, -150.0) # Initialize power data for the y-axis

        self.spectrum_line, = self.axis.plot(
            self.frequency_data,
            self.power_data,
            color ="#1fa8d1",
            linewidth = 1.0,
        ) # Plot the initial spectrum line
        self.axis.set_ylim(-200, -100) # Set the y-axis limits

        ###============================================
        # Store the highlighted AI detection regions
        self.detection_spans = []
        self.detection_labels = []
        ###============================================

        self.figure.tight_layout() # Adjust the layout of the figure to prevent overlap

    def update_spectrum(self, frequency_data, power_data):
        """Update the displayed spectrum values with new frequency and power data."""
        self.spectrum_line.set_xdata(frequency_data) # Update the data of the frequency spectrum line
        self.spectrum_line.set_ydata(power_data) # Update the data of the power spectrum line

        self.axis.set_xlim(frequency_data.min(), frequency_data.max()) # Update the x-axis limits based on the new frequency data

        self.draw_idle() # Redraw the canvas to reflect the updated data

    def get_model_input(self, power_data):
        """Return one normalised spectrum frame for AI testing."""

        minimum_power = np.percentile(power_data, 5)
        maximum_power = np.percentile(power_data, 99)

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

        normalised_data = normalised_data.astype(np.float32)

        # Shape: batch, channel, spectrum width
        return normalised_data[np.newaxis, np.newaxis, :]

    ###============================================
    def clear_detections(self):
        """Remove the current AI detection regions from the spectrum."""
        for span in self.detection_spans:
            span.remove()

        for label in self.detection_labels:
            label.remove()

        self.detection_spans = []
        self.detection_labels = []

        self.draw_idle()


    def set_detections(
        self,
        predictions,
        start_frequency_mhz,
        stop_frequency_mhz,
        image_width,
        confidence_threshold=0.50,
    ):
        """Display AI detections as highlighted RF frequency regions."""
        self.clear_detections()

        frequency_span_mhz = (
            stop_frequency_mhz
            - start_frequency_mhz
        )

        visible_predictions = []

        for prediction in predictions:
            confidence = float(
                prediction.get("confidence", 0.0)
            )

            if confidence < confidence_threshold:
                continue

            centre_x = float(prediction["x"])
            box_width = float(prediction["width"])

            centre_frequency_mhz = (
                start_frequency_mhz
                + (
                    centre_x
                    / image_width
                )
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
            key=lambda detection: detection["confidence"],
            reverse=True,
        )

        for detection_number, detection in enumerate(
            visible_predictions
        ):
            span = self.axis.axvspan(
                detection["lower_frequency_mhz"],
                detection["upper_frequency_mhz"],
                color="#39ff88",
                alpha=0.20,
                linewidth=1.5,
                edgecolor="#39ff88",
            )

            label_text = (
                "{} {:.0%}\n"
                "{:.1f} MHz | BW {:.1f} MHz"
            ).format(
                detection["class"],
                detection["confidence"],
                detection["centre_frequency_mhz"],
                detection["bandwidth_mhz"],
            )

            label_y = (
                -103
                - detection_number * 8
            )

            label = self.axis.text(
                detection["centre_frequency_mhz"],
                label_y,
                label_text,
                color="#39ff88",
                fontsize=8,
                horizontalalignment="center",
                verticalalignment="top",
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
    ###============================================