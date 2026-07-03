"""Small CNN classifier for RAVEN RF System GUI Application"""

import torch
import torch.nn as nn

class RFClassifier(nn.Module):
    """ Classify RF spectrograms into signal categories. """

    def __init__(self, number_of_classes=3):
        """Initialize the CNN layers."""
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        ) 

        self.average_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Linear(32, number_of_classes)

    def forward(self, input_tensor):
        """Run one spectrogram batch through the classifier."""
        output = self.features(input_tensor)
        output = self.average_pool(output)
        output = output.view(output.size(0), -1)
        output = self.classifier(output)

        return output