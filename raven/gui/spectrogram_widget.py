"""Spectrogram display widget for the RAVEN GUI application."""

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure

class SpectrogramWidget(FigureCanvasQTAgg):
    """Display recent PSD frames as a scrolling spectrogram."""

    def __init__(self, parent=None, history_size=80):
        """Initialize the spectrogram display."""
        self.figure = Figure(figsize=(7, 4), facecolor="#05090d", edgecolor="#fff0f0")

        #self.axes = self.figure.add_subplot(111)

        self.figure.subplots_adjust(
            left=0.12,
            right=0.98,
            top=0.90,
            bottom=0.18,
        )

        super().__init__(self.figure)

        self.setParent(parent)

        # Set up the axis for the spectrogram display
        self.axis = self.figure.add_subplot(111)
        self.axis.set_facecolor("#05090d")
        self.axis.set_xlabel("Frequency (MHz)", color="#fff0f0")
        self.axis.set_ylabel("Recent Frames", color="#fff0f0")
        self.axis.set_title("Live RF Spectrogram", color="#20b7e5")
        self.axis.tick_params(colors="#fff0f0")

        for spine in self.axis.spines.values():
            spine.set_edgecolor("#1fa8d1")

        self.history_size = history_size
        self.history = None
        self.image = None

        #self.figure.tight_layout()

    def update_spectrogram(self, frequency_data, power_data):
        """Add one PSD frame to the scrolling spectrogram."""
        if self.history is None:
            self.history = np.full(
                (self.history_size, len(power_data)),
                power_data.min(),
                dtype=np.float32,
            )

            self.image = self.axis.imshow(
                self.history,
                aspect="auto",
                origin="lower",
                cmap="inferno", # Use the 'inferno' colormap for better visibility
                extent=[
                    frequency_data.min(),
                    frequency_data.max(),
                    0,
                    self.history_size,
                ],
            )

        # Roll the history to make room for the new frame and add the new power data
        self.history = np.roll(self.history, -1, axis=0)
        self.history[-1, :] = power_data

        self.image.set_data(self.history)
        self.image.set_extent([
            frequency_data.min(),
            frequency_data.max(),
            0,
            self.history_size,
        ])

        minimum_power = np.percentile(self.history, 5)
        maximum_power = np.percentile(self.history, 99)

        if maximum_power > minimum_power:
            self.image.set_clim(minimum_power, maximum_power)

        self.draw_idle()  # Redraw the canvas to reflect the updated data