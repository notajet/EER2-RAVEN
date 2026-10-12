"""Small offline OFDM test for RAVEN's mobile and broadcast band work.

These are LTE-like and DVB-T-like test signals, NOT standards-compliant
transmissions or over-the-air captures. Do not merge them into a labelled
training set without further validation. No SDR or transmit hardware is used.

Run from the repository root:
    python3 examples/12_test_emulated_bands.py --count 2
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SAMPLE_RATE = 31.25e6
FFT_LENGTH = 16384
HISTORY = 64
BINS = 512
CONFIGS = {
    "lte": {
        "centre_mhz": 780.0,
        "fft_size": 2048,
        "active_carriers": 600,
        "cyclic_prefix": 144,
        "description": "10 MHz-class OFDM with LTE-inspired pilot spacing and symbol schedule; not LTE compliant",
    },
    "dvbt": {
        "centre_mhz": 600.0,
        "fft_size": 8000,
        "active_carriers": 1705,
        "cyclic_prefix": 250,
        "description": "7 MHz 2K-like OFDM with DVB-T-inspired continual and scattered pilots; not DVB-T compliant",
    },
}


def make_iq(config, total_samples, rng, snr_db, offset_mhz):
    """Create a continuous, cyclic-prefix OFDM stream with complex noise."""
    fft_size = config["fft_size"]
    active = config["active_carriers"]
    prefix = config["cyclic_prefix"]
    symbols = []
    length = 0
    symbol_number = 0
    while length < total_samples:
        spectrum = np.zeros(fft_size, dtype=np.complex64)
        carriers = np.arange(-active // 2, active // 2)
        # Random QPSK payload. DC is left vacant to resemble an OFDM null.
        carriers = carriers[carriers != 0]
        qpsk = (2 * rng.randint(0, 2, len(carriers)) - 1) + 1j * (
            2 * rng.randint(0, 2, len(carriers)) - 1
        )
        spectrum[carriers % fft_size] = qpsk / np.sqrt(2.0)
        if fft_size == 2048:
            # Reference-bearing symbols in a repeating 14-symbol schedule.
            # Approximate pilot comb; this is not a 3GPP resource grid.
            if symbol_number % 14 in (0, 4, 7, 11):
                pilots = carriers[(carriers - symbol_number) % 6 == 0]
                spectrum[pilots % fft_size] = (4.0 / 3.0) * (1 if symbol_number % 2 else -1)
            # A periodic full-band reference symbol gives a repeatable timing
            # marker in I/Q without claiming to implement LTE sync channels.
            if symbol_number % 140 == 0:
                spectrum[carriers % fft_size] = (2 * (np.arange(len(carriers)) % 2) - 1)
        else:
            # Continual pilots stay on the same 45 carriers. Scattered pilots
            # move by three carrier indices on successive OFDM symbols.
            continual = carriers[np.linspace(0, len(carriers) - 1, 45).astype(int)]
            scattered = carriers[(carriers - 3 * symbol_number) % 12 == 0]
            spectrum[continual % fft_size] = 4.0 / 3.0
            spectrum[scattered % fft_size] = 4.0 / 3.0
        symbol = np.fft.ifft(spectrum).astype(np.complex64)
        symbol = np.concatenate((symbol[-prefix:], symbol))
        symbols.append(symbol)
        length += len(symbol)
        symbol_number += 1

    iq = np.concatenate(symbols)[:total_samples]
    iq /= np.sqrt(np.mean(np.abs(iq) ** 2))
    time_index = np.arange(total_samples, dtype=np.float64)
    iq *= np.exp(2j * np.pi * offset_mhz * 1e6 / SAMPLE_RATE * time_index)
    noise_power = 10.0 ** (-snr_db / 10.0)
    noise = (rng.randn(total_samples) + 1j * rng.randn(total_samples)) * np.sqrt(
        noise_power / 2.0
    )
    return (iq + noise).astype(np.complex64)


def spectrogram_from_iq(iq):
    """Use the AirReceiver DC removal, Hann PSD and 0.25 dB averaging steps."""
    window = np.hanning(FFT_LENGTH)
    window_power = np.sum(window ** 2)
    rows = []
    averaged = None
    for block in iq.reshape(HISTORY, FFT_LENGTH):
        block = block - np.mean(block)
        transformed = np.fft.fftshift(np.fft.fft(block * window))
        psd = np.abs(transformed) ** 2 / (SAMPLE_RATE * window_power)
        psd_db = 10.0 * np.log10(psd + 1e-20)
        averaged = psd_db if averaged is None else 0.25 * psd_db + 0.75 * averaged
        # Same grouped frequency-bin reduction as 05_dataset_capture.py.
        rows.append(averaged.reshape(BINS, FFT_LENGTH // BINS).mean(axis=1))
    return np.asarray(rows, dtype=np.float32)


def prefix_correlation(iq, fft_size, prefix):
    """Mean normalised cyclic-prefix correlation at the known symbol timing."""
    symbol_length = fft_size + prefix
    count = min(32, len(iq) // symbol_length)
    values = []
    for index in range(count):
        start = index * symbol_length
        first = iq[start:start + prefix]
        repeated = iq[start + fft_size:start + fft_size + prefix]
        numerator = abs(np.vdot(first, repeated))
        denominator = np.linalg.norm(first) * np.linalg.norm(repeated) + 1e-12
        values.append(float(numerator / denominator))
    return float(np.mean(values))


def save_sample(output, label, index, config, seed, snr_db, offset_mhz):
    rng = np.random.RandomState(seed)
    iq = make_iq(config, HISTORY * FFT_LENGTH, rng, snr_db, offset_mhz)
    spectrum = spectrogram_from_iq(iq)
    lo, hi = np.percentile(spectrum, [2, 98])
    image = np.clip((spectrum - lo) / max(hi - lo, 1e-6), 0, 1)

    target = output / label
    target.mkdir(parents=True, exist_ok=True)
    stem = "{}_{:03d}".format(label, index)
    plt.imsave(str(target / (stem + ".png")), image, cmap="inferno", origin="lower")
    np.save(str(target / (stem + ".npy")), spectrum)
    # A single source block is enough to inspect the actual generated I/Q;
    # the full stream can be regenerated with the recorded seed and settings.
    np.save(str(target / (stem + "_iq.npy")), iq[:FFT_LENGTH])
    metadata = {
        "source": "offline_emulation",
        "label": label,
        "standards_compliant": False,
        "description": config["description"],
        "centre_frequency_mhz": config["centre_mhz"],
        "sample_rate_msps": SAMPLE_RATE / 1e6,
        "visible_frequency_mhz": [config["centre_mhz"] - SAMPLE_RATE / 2e6,
                                  config["centre_mhz"] + SAMPLE_RATE / 2e6],
        "fft_size": config["fft_size"],
        "active_carriers": config["active_carriers"],
        "cyclic_prefix_samples": config["cyclic_prefix"],
        "pilot_schedule": ("comb every 6 carriers in symbols 0,4,7,11 of 14; "
                           "periodic reference symbol every 140 symbols")
                          if label == "lte" else
                          "45 continual; scattered every 12 carriers shifting by 3 per symbol",
        "signal_offset_mhz": offset_mhz,
        "snr_db": snr_db,
        "seed": seed,
        "cyclic_prefix_correlation": prefix_correlation(
            iq, config["fft_size"], config["cyclic_prefix"]
        ),
        "spectrogram_shape": list(spectrum.shape),
        "image_normalisation": "individual 2nd to 98th percentile",
    }
    (target / (stem + ".json")).write_text(json.dumps(metadata, indent=2) + "\n")
    print("Saved {} ({:.1f} dB SNR)".format(target / (stem + ".png"), snr_db))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=2, help="Samples per class")
    parser.add_argument("--seed", type=int, default=7201)
    parser.add_argument("--output", type=Path, default=Path("dataset/emulated_test"))
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    for class_index, (label, config) in enumerate(CONFIGS.items()):
        for index in range(args.count):
            seed = args.seed + class_index * 10000 + index
            rng = np.random.RandomState(seed)
            snr_db = float(rng.uniform(7.0, 18.0))
            offset_mhz = float(rng.uniform(-4.0, 4.0))
            save_sample(args.output, label, index, config, seed, snr_db, offset_mhz)


if __name__ == "__main__":
    main()
