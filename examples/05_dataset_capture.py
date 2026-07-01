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


def find_signal_regions(
    frequency_data,
    power_data,
    threshold_db=8.0,
    minimum_bandwidth_mhz=0.5,
):
    """Find continuous frequency regions above the estimated noise floor."""

    noise_floor = float(np.median(power_data))
    detection_threshold = noise_floor + threshold_db

    occupied = power_data > detection_threshold

    # Ignore the centre FFT bins because the AIR-T commonly has
    # a narrow DC / local-oscillator artefact at the centre frequency.
    centre_bin = len(occupied) // 2
    occupied[max(0, centre_bin - 2):centre_bin + 3] = False

    regions = []
    region_start = None

    for index, is_occupied in enumerate(occupied):
        if is_occupied and region_start is None:
            region_start = index

        elif not is_occupied and region_start is not None:
            region_end = index - 1

            start_frequency = float(frequency_data[region_start])
            stop_frequency = float(frequency_data[region_end])
            bandwidth = stop_frequency - start_frequency

            if bandwidth >= minimum_bandwidth_mhz:
                region_power = power_data[region_start:region_end + 1]

                regions.append(
                    {
                        "start_bin": region_start,
                        "stop_bin": region_end,
                        "start_frequency_mhz": start_frequency,
                        "stop_frequency_mhz": stop_frequency,
                        "centre_frequency_mhz": (
                            start_frequency + stop_frequency
                        ) / 2.0,
                        "bandwidth_mhz": bandwidth,
                        "peak_power": float(np.max(region_power)),
                        "noise_floor": noise_floor,
                        "threshold": detection_threshold,
                    }
                )

            region_start = None

    if region_start is not None:
        region_end = len(occupied) - 1

        start_frequency = float(frequency_data[region_start])
        stop_frequency = float(frequency_data[region_end])
        bandwidth = stop_frequency - start_frequency

        if bandwidth >= minimum_bandwidth_mhz:
            region_power = power_data[region_start:region_end + 1]

            regions.append(
                {
                    "start_bin": region_start,
                    "stop_bin": region_end,
                    "start_frequency_mhz": start_frequency,
                    "stop_frequency_mhz": stop_frequency,
                    "centre_frequency_mhz": (
                        start_frequency + stop_frequency
                    ) / 2.0,
                    "bandwidth_mhz": bandwidth,
                    "peak_power": float(np.max(region_power)),
                    "noise_floor": noise_floor,
                    "threshold": detection_threshold,
                }
            )

    return regions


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


def save_sample(
    spectrogram,
    frequency_data,
    region,
    label,
    output_directory,
    sample_number,
    receiver_frequency_mhz,
    sample_rate_msps,
):
    """Save one spectrogram crop and its metadata."""

    start_bin = region["start_bin"]
    stop_bin = region["stop_bin"]

    region_width = stop_bin - start_bin + 1
    padding = max(3, int(region_width * 0.15))

    crop_start = max(0, start_bin - padding)
    crop_stop = min(
        spectrogram.shape[1],
        stop_bin + padding + 1,
    )

    spectrogram_crop = spectrogram[:, crop_start:crop_stop]
    crop_frequencies = frequency_data[crop_start:crop_stop]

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
        spectrogram_crop.astype(np.float32),
    )

    image = normalise_image(spectrogram_crop)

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
        "detected_start_frequency_mhz": region[
            "start_frequency_mhz"
        ],
        "detected_stop_frequency_mhz": region[
            "stop_frequency_mhz"
        ],
        "detected_centre_frequency_mhz": region[
            "centre_frequency_mhz"
        ],
        "detected_bandwidth_mhz": region[
            "bandwidth_mhz"
        ],
        "peak_power_dbfs_hz": region["peak_power"],
        "estimated_noise_floor_dbfs_hz": region["noise_floor"],
        "detection_threshold_dbfs_hz": region["threshold"],
        "crop_start_frequency_mhz": float(crop_frequencies[0]),
        "crop_stop_frequency_mhz": float(crop_frequencies[-1]),
        "spectrogram_shape": list(spectrogram_crop.shape),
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
        help="Class label, for example wifi, bluetooth or unknown.",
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
        help="Number of samples to save.",
    )

    parser.add_argument(
        "--history",
        type=int,
        default=64,
        help="Number of PSD frames in each spectrogram.",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=8.0,
        help="Detection threshold above the noise floor in dB.",
    )

    parser.add_argument(
        "--minimum-bandwidth",
        type=float,
        default=0.5,
        help="Minimum detected signal bandwidth in MHz.",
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
    """Collect labelled samples from the AIR7201-B."""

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

            regions = find_signal_regions(
                frequency_data=frequency_data,
                power_data=power_data,
                threshold_db=arguments.threshold,
                minimum_bandwidth_mhz=(
                    arguments.minimum_bandwidth
                ),
            )

            if not regions:
                print(
                    "\rWaiting for a detectable signal...",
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

            # Use the widest detected region.
            region = max(
                regions,
                key=lambda detected_region: (
                    detected_region["bandwidth_mhz"]
                ),
            )

            spectrogram = np.asarray(
                spectrogram_history,
                dtype=np.float32,
            )

            image_path, array_path, metadata_path = save_sample(
                spectrogram=spectrogram,
                frequency_data=frequency_data,
                region=region,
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
                "  Centre:",
                f"{region['centre_frequency_mhz']:.3f} MHz",
            )
            print(
                "  Bandwidth:",
                f"{region['bandwidth_mhz']:.3f} MHz",
            )
            print(
                "  Peak:",
                f"{region['peak_power']:.2f} dBFS/Hz",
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
        f"sample(s) for class '{arguments.label}'."
    )


if __name__ == "__main__":
    main()