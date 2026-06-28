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

        self.figure.tight_layout() # Adjust the layout of the figure to prevent overlap
        
    def update_spectrum(self, frequency_data, power_data):
        """Update the displayed spectrum values with new frequency and power data."""
        self.spectrum_line.set_xdata(frequency_data) # Update the data of the frequency spectrum line
        self.spectrum_line.set_ydata(power_data) # Update the data of the power spectrum line

        self.axis.set_xlim(frequency_data.min(), frequency_data.max()) # Update the x-axis limits based on the new frequency data

        self.draw_idle() # Redraw the canvas to reflect the updated data

    def get_model_input(self):
        """Return the current spectrogram as a normalised AI input array."""

        if self.history is None:
            return None

        spectrogram = self.history.copy()

        minimum_power = np.percentile(
            spectrogram,
            5,
        )

        maximum_power = np.percentile(
            spectrogram,
            99,
        )

        if maximum_power <= minimum_power:
            return None

        spectrogram = np.clip(
            spectrogram,
            minimum_power,
            maximum_power,
        )

        spectrogram = (
            spectrogram - minimum_power
        ) / (
            maximum_power - minimum_power
        )

        # Add channel and batch dimensions:
        # (frequency/time image) -> (1, 1, height, width)
        spectrogram = spectrogram.astype(
            np.float32
        )

        spectrogram = spectrogram[
            np.newaxis,
            np.newaxis,
            :,
            :,
        ]

        return spectrogram