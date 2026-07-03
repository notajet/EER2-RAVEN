"""Generate one TorchSig spectrogram and matching YOLO labels."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from torchsig.datasets.datasets import TorchSigIterableDataset
from torchsig.transforms.transforms import Spectrogram
from torchsig.utils.defaults import TorchSigDefaults


# ---------------------------------------------------------
# Output configuration
# ---------------------------------------------------------

OUTPUT_DIRECTORY = Path("dataset")
IMAGE_DIRECTORY = OUTPUT_DIRECTORY / "images"
LABEL_DIRECTORY = OUTPUT_DIRECTORY / "labels"

IMAGE_NAME = "sample_0000.png"
LABEL_NAME = "sample_0000.txt"

IMAGE_DIRECTORY.mkdir(parents=True, exist_ok=True)
LABEL_DIRECTORY.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# Detection classes
# ---------------------------------------------------------

CLASS_NAMES = [
    "am",
    "fm",
    "ask",
    "fsk",
    "psk",
    "qam",
    "ofdm",
    "tone",
    "other",
]

CLASS_MAP = {
    class_name: class_index
    for class_index, class_name in enumerate(CLASS_NAMES)
}


# ---------------------------------------------------------
# TorchSig dataset configuration
# ---------------------------------------------------------

dataset_metadata = (
    TorchSigDefaults()
    .default_dataset_metadata
    .copy()
)

dataset_metadata["num_iq_samples_dataset"] = 16384
dataset_metadata["fft_size"] = 128

dataset_metadata["num_signals_min"] = 1
dataset_metadata["num_signals_max"] = 4

dataset_metadata["signal_duration_in_samples_min"] = 4096
dataset_metadata["signal_duration_in_samples_max"] = 16384


dataset = TorchSigIterableDataset(
    metadata=dataset_metadata,
    transforms=[
        Spectrogram(
            fft_size=128,
        ),
    ],
)


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------

def get_class_family(class_name):
    """Convert a TorchSig modulation name into a broad class."""

    name = class_name.lower()

    if "ofdm" in name:
        return "ofdm"

    if "qam" in name:
        return "qam"

    if "psk" in name:
        return "psk"

    if "fsk" in name:
        return "fsk"

    if "ask" in name:
        return "ask"

    if name == "fm" or "wbfm" in name or "nbfm" in name:
        return "fm"

    if name == "am" or "am-" in name:
        return "am"

    if "tone" in name:
        return "tone"

    return "other"


def normalise_spectrogram(spectrogram):
    """Normalise the spectrogram into the range 0 to 1."""

    spectrogram = np.asarray(
        spectrogram,
        dtype=np.float32,
    )

    minimum_value = np.percentile(
        spectrogram,
        5,
    )

    maximum_value = np.percentile(
        spectrogram,
        99,
    )

    if maximum_value <= minimum_value:
        maximum_value = minimum_value + 1e-6

    spectrogram = np.clip(
        spectrogram,
        minimum_value,
        maximum_value,
    )

    spectrogram = (
        spectrogram - minimum_value
    ) / (
        maximum_value - minimum_value
    )

    return spectrogram


def clip(value, minimum=0.0, maximum=1.0):
    """Restrict a number to a selected range."""

    return max(
        minimum,
        min(maximum, value),
    )


def signal_to_yolo_label(
    signal,
    total_bandwidth,
    total_samples,
):
    """Convert one TorchSig component signal into a YOLO label."""

    metadata = signal.metadata

    original_class_name = metadata["class_name"]
    class_family = get_class_family(
        original_class_name
    )

    class_index = CLASS_MAP[class_family]

    centre_frequency = float(
        metadata["center_freq"]
    )

    signal_bandwidth = float(
        metadata["bandwidth"]
    )

    start_sample = float(
        metadata["start_in_samples"]
    )

    duration = float(
        metadata["duration_in_samples"]
    )

    # -----------------------------------------------------
    # Horizontal bounds: frequency
    # -----------------------------------------------------

    frequency_minimum = (
        centre_frequency
        - signal_bandwidth / 2.0
    )

    frequency_maximum = (
        centre_frequency
        + signal_bandwidth / 2.0
    )

    dataset_frequency_minimum = (
        -total_bandwidth / 2.0
    )

    x_minimum = (
        frequency_minimum
        - dataset_frequency_minimum
    ) / total_bandwidth

    x_maximum = (
        frequency_maximum
        - dataset_frequency_minimum
    ) / total_bandwidth

    x_minimum = clip(x_minimum)
    x_maximum = clip(x_maximum)

    # -----------------------------------------------------
    # Vertical bounds: time
    # -----------------------------------------------------

    y_minimum = start_sample / total_samples

    y_maximum = (
        start_sample + duration
    ) / total_samples

    y_minimum = clip(y_minimum)
    y_maximum = clip(y_maximum)

    box_width = x_maximum - x_minimum
    box_height = y_maximum - y_minimum

    if box_width <= 0.0 or box_height <= 0.0:
        return None

    x_centre = (
        x_minimum + x_maximum
    ) / 2.0

    y_centre = (
        y_minimum + y_maximum
    ) / 2.0

    label = (
        f"{class_index} "
        f"{x_centre:.6f} "
        f"{y_centre:.6f} "
        f"{box_width:.6f} "
        f"{box_height:.6f}"
    )

    return {
        "label": label,
        "original_class": original_class_name,
        "class_family": class_family,
        "x_centre": x_centre,
        "y_centre": y_centre,
        "width": box_width,
        "height": box_height,
    }


def save_classes_file():
    """Save the class names used by the YOLO labels."""

    classes_path = OUTPUT_DIRECTORY / "classes.txt"

    with classes_path.open(
        "w",
        encoding="utf-8",
    ) as classes_file:
        for class_name in CLASS_NAMES:
            classes_file.write(
                class_name + "\n"
            )


# ---------------------------------------------------------
# Generate and export one sample
# ---------------------------------------------------------

def main():
    """Generate one real TorchSig sample and export it."""

    sample = next(iter(dataset))

    total_bandwidth = float(
        sample.metadata["bandwidth"]
    )

    total_samples = int(
        sample.metadata["duration_in_samples"]
    )

    # TorchSig produces frequency-by-time data.
    # Transpose it so the exported image uses:
    # horizontal axis = frequency
    # vertical axis = time
    spectrogram = np.asarray(
        sample.data
    ).T

    spectrogram = normalise_spectrogram(
        spectrogram
    )

    image_path = (
        IMAGE_DIRECTORY / IMAGE_NAME
    )

    label_path = (
        LABEL_DIRECTORY / LABEL_NAME
    )

    plt.imsave(
        image_path,
        spectrogram,
        cmap="inferno",
        format="png",
    )

    labels = []

    for signal in sample.component_signals:
        converted_label = signal_to_yolo_label(
            signal=signal,
            total_bandwidth=total_bandwidth,
            total_samples=total_samples,
        )

        if converted_label is not None:
            labels.append(converted_label)

    with label_path.open(
        "w",
        encoding="utf-8",
    ) as label_file:
        for converted_label in labels:
            label_file.write(
                converted_label["label"]
                + "\n"
            )

    save_classes_file()

    print("Saved image:", image_path)
    print("Saved labels:", label_path)
    print("Spectrogram shape:", spectrogram.shape)
    print("Number of signals:", len(labels))

    for index, converted_label in enumerate(labels):
        print(
            "Signal",
            index,
            "| Original class:",
            converted_label["original_class"],
            "| Detection class:",
            converted_label["class_family"],
        )

        print(
            "YOLO:",
            converted_label["label"],
        )


if __name__ == "__main__":
    main()