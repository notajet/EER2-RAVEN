"""AIR7201-B RAVEN receiver and PSD processing module."""

import numpy as np

import SoapySDR
from SoapySDR import SOAPY_SDR_CS16, SOAPY_SDR_RX


class AirReceiver:
    """Receive I/Q samples from the AIR7201-B."""

    def __init__(
        self,
        centre_frequency,
        sample_rate,
        number_of_samples=16384,
        rx_channel=0,
    ):
        """Initialize the AirReceiver with the specified parameters."""

        # Set the receiver parameters
        self.centre_frequency = centre_frequency
        self.sample_rate = sample_rate
        self.number_of_samples = number_of_samples
        self.rx_channel = rx_channel

        self.sdr = None
        self.rx_stream = None

        self.averaged_psd = None
        self.averaging_factor = 0.25

        # Keep the most recent I/Q samples for modulation recognition
        self.latest_iq_samples = None

    def start(self):
        """Configure the receiver and open the sample stream."""

        # Set up the SoapySDR device for the AIR7201-B receiver
        self.sdr = SoapySDR.Device(
            {
                "driver": "SoapyAIRT"
            }
        )

        self.sdr.setSampleRate(
            SOAPY_SDR_RX,
            self.rx_channel,
            self.sample_rate,
        )

        self.sdr.setFrequency(
            SOAPY_SDR_RX,
            self.rx_channel,
            self.centre_frequency,
        )

        self.sdr.setGainMode(
            SOAPY_SDR_RX,
            self.rx_channel,
            True,
        )

        # Setup the RX stream
        self.rx_stream = self.sdr.setupStream(
            SOAPY_SDR_RX,
            SOAPY_SDR_CS16,
            [
                self.rx_channel
            ],
        )

        self.sdr.activateStream(
            self.rx_stream
        )

    def get_spectrum(self):
        """Capture one sample block and calculate its Power Spectral Density (PSD)."""

        if self.sdr is None or self.rx_stream is None:
            raise RuntimeError(
                "Receiver not started. Call start() before get_spectrum()."
            )

        # Create a buffer to hold the received samples
        rx_buffer = np.empty(
            2 * self.number_of_samples,
            dtype=np.int16,
        )

        # Read samples from the RX stream
        result = self.sdr.readStream(
            self.rx_stream,
            [
                rx_buffer
            ],
            self.number_of_samples,
            timeoutUs=200000,
        )

        received_samples = result.ret

        # A negative value will indicate a temporary stream error or timeout
        if received_samples <= 0:
            return None, None

        # Trim the buffer to the actual number of samples received
        rx_buffer = rx_buffer[
            :2 * received_samples
        ]

        # Split the received data into I and Q
        i_samples = rx_buffer[
            0::2
        ].astype(
            np.float32
        )

        q_samples = rx_buffer[
            1::2
        ].astype(
            np.float32
        )

        # Combine I and Q into complex samples
        complex_samples = (
            i_samples
            + 1j * q_samples
        ) / 32768.0

        # Remove the average DC component
        complex_samples = (
            complex_samples
            - np.mean(
                complex_samples
            )
        )

        # Save the latest samples for modulation recognition
        self.latest_iq_samples = complex_samples.astype(
            np.complex64
        )

        window = np.hanning(
            received_samples
        )

        windowed_samples = (
            complex_samples
            * window
        )

        # Compute FFT and shift zero frequency to the centre
        fft_result = np.fft.fftshift(
            np.fft.fft(
                windowed_samples
            )
        )

        window_power = np.sum(
            window ** 2
        )

        # Calculate PSD
        psd = (
            np.abs(
                fft_result
            ) ** 2
        ) / (
            self.sample_rate
            * window_power
        )

        psd_db = 10.0 * np.log10(
            psd + 1e-20
        )

        # Smooth the spectrum using exponential averaging
        if self.averaged_psd is None:
            self.averaged_psd = psd_db

        else:
            self.averaged_psd = (
                self.averaging_factor
                * psd_db
                + (
                    1.0
                    - self.averaging_factor
                )
                * self.averaged_psd
            )

        frequency_offsets = np.fft.fftshift(
            np.fft.fftfreq(
                received_samples,
                d=1.0 / self.sample_rate,
            )
        )

        frequency_data = (
            self.centre_frequency
            + frequency_offsets
        ) / 1e6

        return (
            frequency_data,
            self.averaged_psd,
        )

    def get_iq_samples(
        self,
        sample_count=1024,
    ):
        """Return the latest I/Q samples for modulation recognition."""

        if self.latest_iq_samples is None:
            return None

        if len(
            self.latest_iq_samples
        ) < sample_count:
            return None

        return self.latest_iq_samples[
            :sample_count
        ].copy()

    def stop(self):
        """Close the active receiver stream and release resources."""

        if (
            self.sdr is not None
            and self.rx_stream is not None
        ):
            try:
                self.sdr.deactivateStream(
                    self.rx_stream
                )

            except Exception:
                pass

            try:
                self.sdr.closeStream(
                    self.rx_stream
                )

            except Exception:
                pass

        self.rx_stream = None
        self.sdr = None
        self.averaged_psd = None
        self.latest_iq_samples = None