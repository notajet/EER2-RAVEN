def update_live_spectrum(self):
    """Read and display one live PSD frame."""

    if self.receiver is None:
        return

    frequency_data, power_data = (
        self.receiver.get_spectrum()
    )

    if frequency_data is None:
        return

    self.spectrum_widget.update_spectrum(
        frequency_data,
        power_data,
    )