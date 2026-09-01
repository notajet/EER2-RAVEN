"""Initial modulation recognition test for the RAVEN RF system."""

from __future__ import print_function

import argparse

import matplotlib.pyplot as plt
import numpy as np

# Base this off the Matlab example from https://au.mathworks.com/help/comm/ug/modulation-classification-with-deep-learning.html

MODULATIONS = [
    "BPSK", #Binary Phase Shift Keying
    "QPSK", #Quadrature Phase Shift Keying
    "8PSK", #8 Phase Shift Keying
    "16QAM", #16 Quadrature Amplitude Modulation
    "64QAM", #64 Quadrature Amplitude Modulation
]

# This is a first attempt at atificial signal generation, so bare with any errors
def generate_signal(
        modulation,
        symbol_count=4000, # Number of symbols to generate
        snr_db=10, # Signal to noise ratio in dB
):
    """Generate Synthetic complex I/Q samples for a given modulation type."""
    # Each modulation type has a different constellation.
    # A constellation defines the valid complex symbol locations in the I/Q plane.

    if modulation == "BPSK":
        # BPSK has two phase states
        constellation = np.array(
            [
                -1.0 + 0.0j,
                1.0 + 0.0j,
            ]
        )

    elif modulation == "QPSK":
        # QPSK has four phase states
        constellation = np.array(
            [
                1.0 + 1.0j,
                1.0 - 1.0j,
                -1.0 + 1.0j,
                -1.0 - 1.0j,
            ]
        )

    elif modulation == "8PSK":
        # 8PSK has eight phase states
        phases = np.arange(8) * (2 * np.pi / 8.0)
        constellation = np.exp(1j * phases)

    elif modulation == "16QAM":
        # 16QAM has 16 constellation points arranged in a square grid
        levels = np.array([-3, -1, 1, 3])
        constellation = np.array([
            complex(i_value, q_value)
            for i_value in levels
            for q_value in levels
        ])

    elif modulation == "64QAM":
        # 64QAM has 64 constellation points arranged in a square grid
        levels = np.array([-7, -5, -3, -1, 1, 3, 5, 7])

        # 8 x 8 grid for 64 possible constellation points
        constellation = np.array([
            complex(i_value, q_value)
            for i_value in levels
            for q_value in levels
        ])

    else:
        raise ValueError(
            f"Unsupported modulation type: {modulation}"
        )

    # Normalise the average power so the modulation types are comparable
    constellation = constellation / np.sqrt(
        np.mean(
            np.abs(
                constellation
            ) ** 2
        )
    )

    # Pick random symbols from the constellation
    symbol_indexes = np.random.randint(
        0,
        len(constellation),
        symbol_count,
    )

    samples = constellation[
        symbol_indexes
    ]

    # Work out the current signal power
    signal_power = np.mean(
        np.abs(
            samples
        ) ** 2
    )

    # Convert the SNR into a noise power
    noise_power = (
        signal_power
        / (
            10.0 ** (
                snr_db / 10.0
            )
        )
    )

    # Generate noise for both the real and imaginary parts
    noise = np.sqrt(
        noise_power / 2.0
    ) * (
        np.random.randn(
            symbol_count
        )
        + 1j
        * np.random.randn(
            symbol_count
        )
    )

    # Add the noise to the generated signal
    samples = samples + noise

    return samples.astype(
        np.complex64
    )


def normalise_samples(samples):
    """Normalise the received I/Q samples."""

    # Remove any DC offset
    samples = samples - np.mean(
        samples
    )

    power = np.mean(
        np.abs(
            samples
        ) ** 2
    )

    if power <= 0:
        return samples

    return samples / np.sqrt(
        power
    )


def extract_features(samples):
    """Get some basic features from the I/Q samples."""

    samples = normalise_samples(
        samples
    )

    # Get the amplitude of each complex sample
    amplitude = np.abs(
        samples
    )

    amplitude_mean = np.mean(
        amplitude
    )

    amplitude_std = np.std(
        amplitude
    )

    # Gives an idea of how much the signal amplitude varies
    amplitude_cv = (
        amplitude_std
        / max(
            amplitude_mean,
            1e-9,
        )
    )

    # Complex moments can help separate the different PSK types
    moment_2 = np.abs(
        np.mean(
            samples ** 2
        )
    )

    moment_4 = np.abs(
        np.mean(
            samples ** 4
        )
    )

    moment_8 = np.abs(
        np.mean(
            samples ** 8
        )
    )

    return {
        "amplitude_cv": float(
            amplitude_cv
        ),
        "moment_2": float(
            moment_2
        ),
        "moment_4": float(
            moment_4
        ),
        "moment_8": float(
            moment_8
        ),
    }


def classify_modulation(samples):
    """Make a simple first guess at the modulation type."""

    features = extract_features(
        samples
    )

    amplitude_cv = features[
        "amplitude_cv"
    ]

    moment_2 = features[
        "moment_2"
    ]

    moment_4 = features[
        "moment_4"
    ]

    # PSK should have less amplitude variation than QAM
    # At 10 dB SNR the PSK examples are around 0.21
    if amplitude_cv < 0.30:

        if moment_2 > 0.65:
            prediction = "BPSK"

        elif moment_4 > 0.55:
            prediction = "QPSK"

        else:
            prediction = "8PSK"

    else:
        # Basic split between 16QAM and 64QAM
        # The current test values are around 0.38 and 0.40
        if amplitude_cv < 0.39:
            prediction = "16QAM"

        else:
            prediction = "64QAM"

    return prediction, features


def display_constellation(
        samples,
        actual_modulation,
        predicted_modulation,
):
    """Display the I/Q constellation."""

    # Don't need to plot every sample
    sample_limit = min(
        2000,
        len(samples),
    )

    plt.figure(
        figsize=(
            7,
            7,
        )
    )

    # Real values are I, imaginary values are Q
    plt.scatter(
        samples[:sample_limit].real,
        samples[:sample_limit].imag,
        s=5,
        alpha=0.4,
    )

    plt.xlabel(
        "In-Phase (I)"
    )

    plt.ylabel(
        "Quadrature (Q)"
    )

    plt.title(
        "Actual: {} | Predicted: {}".format(
            actual_modulation,
            predicted_modulation,
        )
    )

    plt.grid(
        True
    )

    plt.axis(
        "equal"
    )

    plt.show()


def main():
    """Run the modulation recognition test."""

    parser = argparse.ArgumentParser(
        description="RAVEN modulation recognition test"
    )

    parser.add_argument(
        "--modulation",
        choices=MODULATIONS,
        default="QPSK",
        help="Modulation type to generate",
    )

    parser.add_argument(
        "--snr",
        type=float,
        default=10.0,
        help="Signal to noise ratio in dB",
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=4000,
        help="Number of symbols to generate",
    )

    args = parser.parse_args()

    # Generate the test signal
    samples = generate_signal(
        modulation=args.modulation,
        symbol_count=args.samples,
        snr_db=args.snr,
    )

    # Try to classify it
    prediction, features = classify_modulation(
        samples
    )

    print("")
    print("RAVEN Modulation Recognition Test")
    print("---------------------------------")

    print(
        "Actual modulation:    {}".format(
            args.modulation
        )
    )

    print(
        "Predicted modulation: {}".format(
            prediction
        )
    )

    print("")
    print("Extracted features:")

    for feature_name, feature_value in features.items():
        print(
            "  {:15s}: {:.4f}".format(
                feature_name,
                feature_value,
            )
        )

    print("")

    # Show the generated constellation
    display_constellation(
        samples,
        args.modulation,
        prediction,
    )


if __name__ == "__main__":
    main()