"""Generate a synthetic modulation dataset for RAVEN."""

from __future__ import print_function

import argparse
import csv
import os

import numpy as np


MODULATIONS = [
    "BPSK",
    "QPSK",
    "8PSK",
    "16QAM",
    "64QAM",
]


def create_constellation(modulation):
    """Create the constellation points for a modulation type."""

    if modulation == "BPSK":
        constellation = np.array(
            [
                -1.0 + 0.0j,
                1.0 + 0.0j,
            ]
        )

    elif modulation == "QPSK":
        constellation = np.array(
            [
                1.0 + 1.0j,
                1.0 - 1.0j,
                -1.0 + 1.0j,
                -1.0 - 1.0j,
            ]
        )

    elif modulation == "8PSK":
        phases = np.arange(8) * (
            2.0 * np.pi / 8.0
        )

        constellation = np.exp(
            1j * phases
        )

    elif modulation == "16QAM":
        levels = np.array(
            [
                -3,
                -1,
                1,
                3,
            ]
        )

        constellation = np.array(
            [
                complex(i_value, q_value)
                for i_value in levels
                for q_value in levels
            ]
        )

    elif modulation == "64QAM":
        levels = np.array(
            [
                -7,
                -5,
                -3,
                -1,
                1,
                3,
                5,
                7,
            ]
        )

        constellation = np.array(
            [
                complex(i_value, q_value)
                for i_value in levels
                for q_value in levels
            ]
        )

    else:
        raise ValueError(
            "Unsupported modulation type: {}".format(
                modulation
            )
        )

    # Normalise average constellation power
    constellation = constellation / np.sqrt(
        np.mean(
            np.abs(
                constellation
            ) ** 2
        )
    )

    return constellation


def generate_frame(
        modulation,
        sample_count=1024,
        snr_db=10.0,
):
    """Generate one synthetic I/Q frame."""

    constellation = create_constellation(
        modulation
    )

    # Pick random symbols
    symbol_indexes = np.random.randint(
        0,
        len(constellation),
        sample_count,
    )

    samples = constellation[
        symbol_indexes
    ]

    # Work out signal power
    signal_power = np.mean(
        np.abs(
            samples
        ) ** 2
    )

    # Convert SNR into noise power
    noise_power = (
        signal_power
        / (
            10.0 ** (
                snr_db / 10.0
            )
        )
    )

    # Generate complex Gaussian noise
    noise = np.sqrt(
        noise_power / 2.0
    ) * (
        np.random.randn(
            sample_count
        )
        + 1j
        * np.random.randn(
            sample_count
        )
    )

    samples = samples + noise

    return samples.astype(
        np.complex64
    )


def generate_dataset(
        output_folder,
        frames_per_class,
        sample_count,
        minimum_snr,
        maximum_snr,
):
    """Generate and save the modulation dataset."""

    if not os.path.exists(
        output_folder
    ):
        os.makedirs(
            output_folder
        )

    metadata_path = os.path.join(
        output_folder,
        "metadata.csv",
    )

    metadata_rows = []

    total_frames = (
        len(MODULATIONS)
        * frames_per_class
    )

    generated_frames = 0

    for modulation in MODULATIONS:

        print("")
        print(
            "Generating {}...".format(
                modulation
            )
        )

        modulation_folder = os.path.join(
            output_folder,
            modulation,
        )

        if not os.path.exists(
            modulation_folder
        ):
            os.makedirs(
                modulation_folder
            )

        for frame_number in range(
                frames_per_class
        ):

            # Pick a random SNR for each frame
            snr_db = np.random.uniform(
                minimum_snr,
                maximum_snr,
            )

            samples = generate_frame(
                modulation=modulation,
                sample_count=sample_count,
                snr_db=snr_db,
            )

            file_name = "{}_{:05d}.npy".format(
                modulation,
                frame_number,
            )

            file_path = os.path.join(
                modulation_folder,
                file_name,
            )

            np.save(
                file_path,
                samples,
            )

            metadata_rows.append(
                [
                    file_name,
                    modulation,
                    snr_db,
                    sample_count,
                ]
            )

            generated_frames += 1

            # Print progress every 100 frames
            if (
                frame_number + 1
            ) % 100 == 0:

                print(
                    "  {} / {} frames".format(
                        frame_number + 1,
                        frames_per_class,
                    )
                )

    # Save information about every generated frame
    with open(
        metadata_path,
        "w",
    ) as metadata_file:

        writer = csv.writer(
            metadata_file
        )

        writer.writerow(
            [
                "file_name",
                "modulation",
                "snr_db",
                "sample_count",
            ]
        )

        writer.writerows(
            metadata_rows
        )

    print("")
    print("Dataset generation complete")
    print("---------------------------")

    print(
        "Frames generated: {}".format(
            generated_frames
        )
    )

    print(
        "Expected frames:  {}".format(
            total_frames
        )
    )

    print(
        "Samples per frame: {}".format(
            sample_count
        )
    )

    print(
        "SNR range: {:.1f} to {:.1f} dB".format(
            minimum_snr,
            maximum_snr,
        )
    )

    print(
        "Saved to: {}".format(
            output_folder
        )
    )


def main():
    """Run the dataset generator."""

    parser = argparse.ArgumentParser(
        description=(
            "Generate synthetic I/Q data "
            "for modulation recognition"
        )
    )

    parser.add_argument(
        "--output",
        default="dataset/modulation",
        help="Output folder for the dataset",
    )

    parser.add_argument(
        "--frames",
        type=int,
        default=1000,
        help="Frames to generate per modulation type",
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=1024,
        help="Number of complex I/Q samples per frame",
    )

    parser.add_argument(
        "--snr-min",
        type=float,
        default=0.0,
        help="Minimum SNR in dB",
    )

    parser.add_argument(
        "--snr-max",
        type=float,
        default=30.0,
        help="Maximum SNR in dB",
    )

    args = parser.parse_args()

    generate_dataset(
        output_folder=args.output,
        frames_per_class=args.frames,
        sample_count=args.samples,
        minimum_snr=args.snr_min,
        maximum_snr=args.snr_max,
    )


if __name__ == "__main__":
    main()