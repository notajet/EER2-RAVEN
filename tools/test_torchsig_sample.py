"""Generate and inspect one TorchSig detection sample."""

from torchsig.datasets.datasets import TorchSigIterableDataset
from torchsig.transforms.transforms import Spectrogram
from torchsig.utils.defaults import TorchSigDefaults


dataset_metadata = TorchSigDefaults().default_dataset_metadata.copy()

dataset_metadata["num_iq_samples_dataset"] = 16384
dataset_metadata["fft_size"] = 128
dataset_metadata["num_signals_min"] = 1
dataset_metadata["num_signals_max"] = 4

dataset_metadata["signal_duration_in_samples_min"] = 4096
dataset_metadata["signal_duration_in_samples_max"] = 16384

dataset_metadata["num_samples"] = None

dataset = TorchSigIterableDataset(
    metadata=dataset_metadata,
    transforms=[
        Spectrogram(
            fft_size=dataset_metadata["fft_size"]
        ),
    ],
)

sample = next(iter(dataset))

print("Returned type:", type(sample))
print("Spectrogram type:", type(sample.data))
print("Spectrogram shape:", sample.data.shape)
print("Number of signals:", len(sample.component_signals))

for index, signal in enumerate(sample.component_signals):
    print(
        "Signal",
        index,
        "class:",
        signal.metadata["class_name"],
        "centre frequency:",
        signal.metadata["center_freq"],
        "bandwidth:",
        signal.metadata["bandwidth"],
        "start:",
        signal.metadata["start_in_samples"],
        "duration:",
        signal.metadata["duration_in_samples"],
    )