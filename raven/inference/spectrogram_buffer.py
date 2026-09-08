"""Build fixed-size spectrogram inputs from live PSD frames."""

import numpy as np
from matplotlib import cm


class SpectrogramBuffer:
    """Store recent PSD frames and then prep them for AI inference."""

    def __init__(self, history_size=128, frequency_bins=128):
        """Initialize an empty spectrogram history."""
        self.history_size = history_size
        self.frequency_bins = frequency_bins
        self.history = None

        # Count the number of real frames added to the buffer
        self.frame_count = 0


    def create_frame(self, power_data):
        """Add one PSD frame to the rolling spectrogram."""
        reduced_frame = self._resize_frame(
            power_data,
            self.frequency_bins,
        )

        # If the history is empty, initialize it with the first frame
        if self.history is None:
            self.history = np.full(
                (
                    self.history_size,
                    self.frequency_bins,
                ),
                reduced_frame.min(),
                dtype=np.float32,
            )

        # Roll the history to make room for the new frame
        self.history = np.roll(
            self.history,
            -1,
            axis=0,
        )

        self.history[-1, :] = reduced_frame

        self.frame_count += 1


    def _resize_frame(self, power_data, output_size):
        """Reduce one PSD frame to a fixed number of frequency bins."""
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

        return resized_frame.astype(
            np.float32
        )


    def get_model_input(self):
        """Return the current spectrogram as a normalized model input for AI inference."""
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

        return spectrogram[
            np.newaxis,
            np.newaxis,
            :,
            :,
        ]


    ###============================================
    def is_ready(self):
        """Return whether enough real frames have entered the buffer."""
        return (
            self.history is not None
            and self.frame_count >= 20
        )


    @staticmethod
    def spectrogram_to_image(spectrogram):
        """Convert a spectrogram into the standard RGB AI image."""
        if spectrogram is None:
            return None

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

        normalized = np.clip(
            spectrogram,
            minimum_power,
            maximum_power,
        )

        normalized = (
            normalized - minimum_power
        ) / (
            maximum_power - minimum_power
        )

        # Match dataset image orientation
        normalized = np.flipud(
            normalized
        )

        colour_map = cm.get_cmap(
            "inferno"
        )

        rgb_image = colour_map(
            normalized
        )[:, :, :3]

        rgb_image = (
            rgb_image * 255.0
        ).astype(
            np.uint8
        )

        return rgb_image


    def get_model_image(self):
        """Return the current spectrogram as the standard RGB AI image."""
        if self.history is None:
            return None

        return self.spectrogram_to_image(
            self.history
        )
    ###============================================