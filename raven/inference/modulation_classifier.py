"""Modulation classifier for RAVEN."""

from __future__ import print_function

import numpy as np
import torch
import torch.nn as nn


MODULATIONS = [
    "BPSK",
    "QPSK",
    "8PSK",
    "16QAM",
    "64QAM",
    "UNKNOWN",
]


class ModulationCNN(nn.Module):

    def __init__(self):

        super(ModulationCNN, self).__init__()

        self.features = nn.Sequential(

            nn.Conv1d(
                2,
                32,
                kernel_size=7,
                padding=3,
            ),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(
                32,
                64,
                kernel_size=5,
                padding=2,
            ),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(
                64,
                128,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                128 * 128,
                256,
            ),

            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(
                256,
                len(MODULATIONS),
            ),
        )

    def forward(self, x):

        x = self.features(
            x
        )

        x = self.classifier(
            x
        )

        return x


class ModulationClassifier:

    def __init__(
            self,
            model_path="raven/models/modulation/modulation_cnn_v1.pth",
    ):

        if torch.cuda.is_available():
            self.device = torch.device(
                "cuda"
            )

        else:
            self.device = torch.device(
                "cpu"
            )

        print(
            "Loading modulation model on {}".format(
                self.device
            )
        )

        self.model = ModulationCNN()

        self.model.load_state_dict(
            torch.load(
                model_path,
                map_location=self.device,
            )
        )

        self.model.to(
            self.device
        )

        self.model.eval()


    def predict(
        self,
        samples,
    ):
        """Predict modulation from 1024 complex I/Q samples."""

        samples = np.asarray(
            samples,
            dtype=np.complex64,
        )

        # Model expects exactly 1024 samples
        if len(samples) < 1024:
            return None

        samples = samples[
            :1024
        ]

        # Remove DC offset
        samples = (
            samples
            - np.mean(
                samples
            )
        )

        # Normalise power
        power = np.mean(
            np.abs(
                samples
            ) ** 2
        )

        if power > 0:

            samples = (
                samples
                / np.sqrt(
                    power
                )
            )

        # Split complex samples into I and Q channels
        iq_data = np.stack(
            [
                samples.real,
                samples.imag,
            ],
            axis=0,
        ).astype(
            np.float32
        )

        # Add batch dimension
        # [2, 1024] -> [1, 2, 1024]
        input_tensor = torch.from_numpy(
            iq_data
        ).unsqueeze(
            0
        ).to(
            self.device
        )

        with torch.no_grad():

            output = self.model(
                input_tensor
            )

            probabilities = torch.softmax(
                output,
                dim=1,
            )

            confidence, prediction = torch.max(
                probabilities,
                dim=1,
            )

        class_index = prediction.item()

        return {
            "modulation": MODULATIONS[
                class_index
            ],

            "confidence": float(
                confidence.item()
            ),

            # Include the same processed I/Q block used by
            # the model so the GUI can plot the constellation.
            "iq_samples": samples.copy(),
        }