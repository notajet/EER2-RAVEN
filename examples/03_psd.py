#!/usr/bin/env python3

"""
03_plot_psd.py

Receive one block of I/Q samples from the Deepwave AIR7201-B
and display the estimated power spectral density.

This example uses:
- SoapySDR for receiving samples
- NumPy for signal processing
- Matplotlib for plotting
"""

import numpy as np
from matplotlib import pyplot as plt

import SoapySDR
from SoapySDR import SOAPY_SDR_CS16, SOAPY_SDR_RX


# ---------------------------------------------------------------------
# Receiver settings
# ---------------------------------------------------------------------

rx_channel = 0

number_of_samples = 16384

sample_rate = 31.25e6

centre_frequency = 2.4e9

use_agc = True

timeout_us = int(5e6)

adc_bits = 16


# ---------------------------------------------------------------------
# Connect to the AIR7201-B
# ---------------------------------------------------------------------

print("Connecting to AIR7201-B...")

sdr = SoapySDR.Device(
    {
        "driver": "SoapyAIRT"
    }
)

sdr.setSampleRate(
    SOAPY_SDR_RX,
    rx_channel,
    sample_rate
)

sdr.setGainMode(
    SOAPY_SDR_RX,
    rx_channel,
    use_agc
)

sdr.setFrequency(
    SOAPY_SDR_RX,
    rx_channel,
    centre_frequency
)


# ---------------------------------------------------------------------
# Configure the receive stream
# ---------------------------------------------------------------------

rx_buffer = np.empty(
    2 * number_of_samples,
    dtype=np.int16
)

rx_stream = sdr.setupStream(
    SOAPY_SDR_RX,
    SOAPY_SDR_CS16,
    [rx_channel]
)

sdr.activateStream(rx_stream)


# ---------------------------------------------------------------------
# Receive one block of samples
# ---------------------------------------------------------------------

print("Receiving samples...")

stream_result = sdr.readStream(
    rx_stream,
    [rx_buffer],
    number_of_samples,
    timeoutUs=timeout_us
)

received_samples = stream_result.ret


sdr.deactivateStream(rx_stream)
sdr.closeStream(rx_stream)


if received_samples <= 0:
    raise RuntimeError(
        "No samples were received. SoapySDR error code: {}".format(
            received_samples
        )
    )


print(
    "Received {} complex samples.".format(
        received_samples
    )
)


# Only use the samples that were successfully received.
rx_buffer = rx_buffer[:2 * received_samples]


# ---------------------------------------------------------------------
# Convert interleaved I/Q values into complex samples
# ---------------------------------------------------------------------

i_samples = rx_buffer[0::2].astype(np.float32)

q_samples = rx_buffer[1::2].astype(np.float32)


# Normalise the signed 16-bit ADC values.
full_scale = float(2 ** (adc_bits - 1))

complex_samples = (
    i_samples + 1j * q_samples
) / full_scale


# Remove any constant DC offset.
complex_samples = (
    complex_samples
    - np.mean(complex_samples)
)


# ---------------------------------------------------------------------
# Calculate the PSD
# ---------------------------------------------------------------------

window = np.hanning(received_samples)

windowed_samples = complex_samples * window


fft_result = np.fft.fft(
    windowed_samples
)

fft_result = np.fft.fftshift(
    fft_result
)


# Periodogram PSD estimate.
window_power = np.sum(window ** 2)

psd = (
    np.abs(fft_result) ** 2
) / (
    sample_rate * window_power
)


# Prevent log10(0).
small_value = 1e-20

psd_db = 10 * np.log10(
    psd + small_value
)


# ---------------------------------------------------------------------
# Generate the absolute frequency axis
# ---------------------------------------------------------------------

frequency_offset = np.fft.fftfreq(
    received_samples,
    d=1.0 / sample_rate
)

frequency_offset = np.fft.fftshift(
    frequency_offset
)

frequency_axis = (
    centre_frequency + frequency_offset
) / 1e9


# ---------------------------------------------------------------------
# Display the PSD
# ---------------------------------------------------------------------

plt.figure(
    figsize=(11, 6)
)

plt.plot(
    frequency_axis,
    psd_db
)

plt.title(
    "AIR7201-B Power Spectral Density"
)

plt.xlabel(
    "Frequency (GHz)"
)

plt.ylabel(
    "PSD (dBFS/Hz)"
)

plt.grid(
    True
)

plt.tight_layout()

plt.show()
