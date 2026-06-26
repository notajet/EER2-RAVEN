"""Spectrum display widget for RAVEN."""

import numpy as np

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure


class SpectrumWidget(FigureCanvasQTAgg):

    def __init__(self, parent=None):
        self.figure = Figure(
            figsize=(7, 4),
            facecolor="#05090d",
        )

        super().__init__(self.figure)

        self.setParent(parent)

        self.axis = self.figure.add_subplot(111)

        self.axis.set_facecolor("#05090d")

        self.axis.set_title(
            "Live RF Spectrum",
            color="#20b7e5",
        )

        self.axis.set_xlabel(
            "Frequency (MHz)",
            color="#d9edf5",
        )

        self.axis.set_ylabel(
            "Power (dB)",
            color="#d9edf5",
        )

        self.axis.tick_params(
            colors="#d9edf5",
        )

        self.axis.grid(
            True,
            color="#193846",
        )

        for spine in self.axis.spines.values():
            spine.set_color("#1fa8d1")

        self.frequency_data = np.linspace(
            2384.375,
            2415.625,
            1024,
        )

        self.power_data = np.full(
            1024,
            -150.0,
        )

        self.spectrum_line, = self.axis.plot(
            self.frequency_data,
            self.power_data,
            color="#20b7e5",
            linewidth=1.0,
        )

        self.axis.set_ylim(
            -180,
            -100,
        )

        self.figure.tight_layout()

    def update_spectrum(self, frequency_data, power_data):
        """Update the displayed spectrum values."""

        self.spectrum_line.set_xdata(
            frequency_data
        )

        self.spectrum_line.set_ydata(
            power_data
        )

        self.axis.set_xlim(
            frequency_data[0],
            frequency_data[-1],
        )

        self.draw_idle()