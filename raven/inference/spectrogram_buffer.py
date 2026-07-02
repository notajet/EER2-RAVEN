"""Build fixed-size spectrogram inputs from live PSD frames."""

import numpy as np
from matplotlib import cm


class SpectrogramBuffer:
    """Store recent PSD frames and prepare them for AI inference."""

    def __init__(
        self,
        history_size=256,
        frequency_bins=512,
    ):
        """Initialize an empty spectrogram history."""
        self.history_size = history_size
        self.frequency_bins = frequency_bins

        self.history = None
        self.frame_count = 0

    def create_frame(self, power_data):
        """Add one PSD frame to the rolling spectrogram."""
        reduced_frame = self._resize_frame(
            power_data,
            self.frequency_bins,
        )

        if self.history is None:
            self.history = np.full(
                (
                    self.history_size,
                    self.frequency_bins,
                ),
                reduced_frame.min(),
                dtype=np.float32,
            )

        self.history = np.roll(
            self.history,
            -1,
            axis=0,
        )

        self.history[-1, :] = reduced_frame
        self.frame_count += 1

    def _resize_frame(self, power_data, output_size):
        """Resize one PSD frame to a fixed number of bins."""
        input_positions = np.linspace(
            0.0,
            1.0,
            len(power_data),
        )

        output_positions = np.linspace(
            0.0,
            1.0,
            output_size,
        )

        resized_frame = np.interp(
            output_positions,
            input_positions,
            power_data,
        )

        return resized_frame.astype(np.float32)

    def is_ready(self):
        """Return whether enough live frames have been received."""
        return (
            self.history is not None
            and self.frame_count >= 20
        )

    def get_normalised_spectrogram(self):
        """Return the current normalized spectrogram."""
        if self.history is None:
            return None

        minimum_power = np.percentile(
            self.history,
            5,
        )

        maximum_power = np.percentile(
            self.history,
            99,
        )

        if maximum_power <= minimum_power:
            return None

        spectrogram = np.clip(
            self.history,
            minimum_power,
            maximum_power,
        )

        spectrogram = (
            spectrogram - minimum_power
        ) / (
            maximum_power - minimum_power
        )

        return spectrogram.astype(np.float32)

    def get_model_input(self):
        """Return the spectrogram with batch and channel axes."""
        spectrogram = self.get_normalised_spectrogram()

        if spectrogram is None:
            return None

        return spectrogram[
            np.newaxis,
            np.newaxis,
            :,
            :,
        ]

    def get_model_image(self):
        """Return a 512 by 256 RGB image for Roboflow."""
        spectrogram = self.get_normalised_spectrogram()

        if spectrogram is None:
            return None

        # Match the lower-origin spectrogram orientation.
        display_spectrogram = np.flipud(
            spectrogram
        )

        colour_map = cm.get_cmap("inferno")

        rgb_image = colour_map(
            display_spectrogram
        )[:, :, :3]

        rgb_image = (
            rgb_image * 255.0
        ).astype(np.uint8)

        return rgb_image