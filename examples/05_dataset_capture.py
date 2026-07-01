"""Collect labelled RF spectrogram samples using the AIR7201-B."""

import argparse
import json
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# Allow example scripts to import modules from the raven folder.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "raven"))

from radio.receiver import AirReceiver


def normalise_image(image):
    """Normalise a spectrogram for saving as an image."""

    image = np.asarray(image, dtype=np.float32)

    lower_limit = np.percentile(image, 2)
    upper_limit = np.percentile(image, 98)

    if upper_limit <= lower_limit:
        upper_limit = lower_limit + 1e-6

    image = np.clip(
        image,
        lower_limit,
        upper_limit,
    )

    return (
        image - lower_limit
    ) / (
        upper_limit - lower_limit
    )


def resize_frequency_bins(spectrogram, target_bins=512):
    """Reduce the number of frequency bins by averaging groups."""

    spectrogram = np.asarray(
        spectrogram,
        dtype=np.float32,
    )

    rows, original_bins = spectrogram.shape

    if original_bins <= target_bins:
        return spectrogram

    usable_bins = (
        original_bins // target_bins
    ) * target_bins

    spectrogram = spectrogram[:, :usable_bins]

    spectrogram = spectrogram.reshape(
        rows,
        target_bins,
        usable_bins // target_bins,
    ).mean(axis=2)

    return spectrogram


def save_sample(
    spectrogram,
    frequency_data,
    label,
    output_directory,
    sample_number,
    receiver_frequency_mhz,
    sample_rate_msps,
):
    """Save one complete spectrogram and its metadata."""

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    sample_name = f"{label}_{sample_number:04d}_{timestamp}"

    image_directory = output_directory / label / "images"
    array_directory = output_directory / label / "arrays"
    metadata_directory = output_directory / label / "metadata"

    image_directory.mkdir(parents=True, exist_ok=True)
    array_directory.mkdir(parents=True, exist_ok=True)
    metadata_directory.mkdir(parents=True, exist_ok=True)

    image_path = image_directory / f"{sample_name}.png"
    array_path = array_directory / f"{sample_name}.npy"
    metadata_path = metadata_directory / f"{sample_name}.json"

    np.save(
        array_path,
        spectrogram.astype(np.float32),
    )

    image = normalise_image(spectrogram)

    plt.imsave(
        str(image_path),
        image,
        cmap="inferno",
        origin="lower",
    )

    metadata = {
        "label": label,
        "capture_time": datetime.now().isoformat(),
        "receiver_centre_frequency_mhz": receiver_frequency_mhz,
        "receiver_sample_rate_msps": sample_rate_msps,
        "start_frequency_mhz": float(frequency_data[0]),
        "stop_frequency_mhz": float(frequency_data[-1]),
        "spectrogram_shape": list(spectrogram.shape),
        "image_file": str(image_path),
        "array_file": str(array_path),
    }

    with metadata_path.open("w", encoding="utf-8") as metadata_file:
        json.dump(
            metadata,
            metadata_file,
            indent=4,
        )

    return image_path, array_path, metadata_path


def parse_arguments():
    """Read command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Collect labelled RF spectrogram samples "
            "using the AIR7201-B."
        )
    )

    parser.add_argument(
        "--label",
        required=True,
        help="Capture label, for example wifi, bluetooth or unknown.",
    )

    parser.add_argument(
        "--frequency",
        type=float,
        default=2437.0,
        help="Receiver centre frequency in MHz.",
    )

    parser.add_argument(
        "--sample-rate",
        type=float,
        default=31.25,
        help="Receiver sample rate in MS/s.",
    )

    parser.add_argument(
        "--count",
        type=int,
        default=20,
        help="Number of spectrograms to save.",
    )

    parser.add_argument(
        "--history",
        type=int,
        default=64,
        help="Number of PSD frames in each spectrogram.",
    )

    parser.add_argument(
        "--frequency-bins",
        type=int,
        default=512,
        help="Number of frequency bins in each saved spectrogram.",
    )

    parser.add_argument(
        "--cooldown",
        type=float,
        default=1.0,
        help="Minimum time between saved samples in seconds.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dataset"),
        help="Dataset output directory.",
    )

    return parser.parse_args()


def main():
    """Collect labelled spectrograms from the AIR7201-B."""

    arguments = parse_arguments()

    centre_frequency_hz = arguments.frequency * 1e6
    sample_rate_hz = arguments.sample_rate * 1e6

    receiver = AirReceiver(
        centre_frequency=centre_frequency_hz,
        sample_rate=sample_rate_hz,
    )

    spectrogram_history = deque(
        maxlen=arguments.history,
    )

    saved_samples = 0
    last_save_time = 0.0

    print("RAVEN Dataset Capture")
    print("---------------------")
    print("Label:", arguments.label)
    print("Centre frequency:", arguments.frequency, "MHz")
    print("Sample rate:", arguments.sample_rate, "MS/s")
    print("Target samples:", arguments.count)
    print("History frames:", arguments.history)
    print("Saved frequency bins:", arguments.frequency_bins)
    print("Output directory:", arguments.output)
    print()
    print("Press Ctrl+C to stop early.")
    print()

    try:
        receiver.start()

        while saved_samples < arguments.count:
            frequency_data, power_data = receiver.get_spectrum()

            if frequency_data is None or power_data is None:
                continue

            frequency_data = np.asarray(
                frequency_data,
                dtype=np.float32,
            )

            power_data = np.asarray(
                power_data,
                dtype=np.float32,
            )

            spectrogram_history.append(
                power_data.copy()
            )

            if len(spectrogram_history) < arguments.history:
                print(
                    f"\rBuilding spectrogram history: "
                    f"{len(spectrogram_history)}/"
                    f"{arguments.history}",
                    end="",
                    flush=True,
                )
                continue

            current_time = time.time()

            if (
                current_time - last_save_time
                < arguments.cooldown
            ):
                continue

            spectrogram = np.asarray(
                spectrogram_history,
                dtype=np.float32,
            )

            spectrogram = resize_frequency_bins(
                spectrogram,
                target_bins=arguments.frequency_bins,
            )

            image_path, array_path, metadata_path = save_sample(
                spectrogram=spectrogram,
                frequency_data=frequency_data,
                label=arguments.label,
                output_directory=arguments.output,
                sample_number=saved_samples,
                receiver_frequency_mhz=arguments.frequency,
                sample_rate_msps=arguments.sample_rate,
            )

            saved_samples += 1
            last_save_time = current_time

            print()
            print(
                f"Saved sample {saved_samples}/"
                f"{arguments.count}"
            )
            print(
                "  Frequency range:",
                f"{frequency_data[0]:.3f} to "
                f"{frequency_data[-1]:.3f} MHz",
            )
            print(
                "  Spectrogram shape:",
                spectrogram.shape,
            )
            print("  Image:", image_path)
            print("  Array:", array_path)
            print("  Metadata:", metadata_path)
            print()

    except KeyboardInterrupt:
        print()
        print("Capture stopped by user.")

    finally:
        receiver.stop()

    print()
    print(
        f"Finished. Saved {saved_samples} "
        f"spectrogram(s) for label '{arguments.label}'."
    )


if __name__ == "__main__":
    main()