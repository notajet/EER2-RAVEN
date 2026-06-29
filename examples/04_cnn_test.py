"""Test the RF spectrogram CNN structure."""

import sys

import torch

sys.path.insert(0, ".")
from raven.inference.cnn_classifier import RFClassifier

model = RFClassifier(
    number_of_classes=3
)

test_input = torch.rand(
    1,
    1,
    128,
    128,
)

output = model(test_input)

print("Input shape:", test_input.shape)
print("Output shape:", output.shape)
print("Raw output:", output)