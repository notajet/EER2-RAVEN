"""Train a simple modulation CNN for RAVEN."""

from __future__ import print_function

import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split


MODULATIONS = [
    "BPSK",
    "QPSK",
    "8PSK",
    "16QAM",
    "64QAM",
    "UNKNOWN",
]


class ModulationDataset(Dataset):

    def __init__(self, dataset_folder="dataset/modulation"):
        self.samples = []

        for class_index, modulation in enumerate(MODULATIONS):

            modulation_folder = os.path.join(
                dataset_folder,
                modulation,
            )

            for file_name in os.listdir(modulation_folder):

                if file_name.endswith(".npy"):

                    file_path = os.path.join(
                        modulation_folder,
                        file_name,
                    )

                    self.samples.append(
                        (
                            file_path,
                            class_index,
                        )
                    )

        random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        file_path, label = self.samples[index]

        samples = np.load(file_path)

        # Split the complex samples into I and Q channels
        iq_data = np.stack(
            [
                samples.real,
                samples.imag,
            ],
            axis=0,
        ).astype(np.float32)

        return (
            torch.from_numpy(iq_data),
            torch.tensor(
                label,
                dtype=torch.long,
            ),
        )


class ModulationCNN(nn.Module):

    def __init__(self):

        super(
            ModulationCNN,
            self,
        ).__init__()

        self.features = nn.Sequential(

            nn.Conv1d(
                2,
                32,
                kernel_size=7,
                padding=3,
            ),

            nn.ReLU(),

            nn.MaxPool1d(
                2
            ),

            nn.Conv1d(
                32,
                64,
                kernel_size=5,
                padding=2,
            ),

            nn.ReLU(),

            nn.MaxPool1d(
                2
            ),

            nn.Conv1d(
                64,
                128,
                kernel_size=3,
                padding=1,
            ),

            nn.ReLU(),

            nn.MaxPool1d(
                2
            ),
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                128 * 128,
                256,
            ),

            nn.ReLU(),

            nn.Dropout(
                0.3
            ),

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


def get_accuracy(
        model,
        data_loader,
        device,
):
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for inputs, labels in data_loader:

            inputs = inputs.to(
                device
            )

            labels = labels.to(
                device
            )

            outputs = model(
                inputs
            )

            predictions = torch.argmax(
                outputs,
                dim=1,
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(
                0
            )

    return (
        100.0
        * correct
        / total
    )


def train_model():

    print("")
    print("RAVEN Modulation CNN Training")
    print("-----------------------------")

    if torch.cuda.is_available():
        device = torch.device(
            "cuda"
        )

    else:
        device = torch.device(
            "cpu"
        )

    print(
        "Training device: {}".format(
            device
        )
    )

    dataset = ModulationDataset()

    print(
        "Total samples: {}".format(
            len(dataset)
        )
    )

    print(
        "Classes: {}".format(
            len(MODULATIONS)
        )
    )

    print(
        "Modulations: {}".format(
            ", ".join(
                MODULATIONS
            )
        )
    )

    # 80% training, 20% validation
    training_size = int(
        0.8
        * len(dataset)
    )

    validation_size = (
        len(dataset)
        - training_size
    )

    training_dataset, validation_dataset = random_split(
        dataset,
        [
            training_size,
            validation_size,
        ],
    )

    training_loader = DataLoader(
        training_dataset,
        batch_size=32,
        shuffle=True,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=32,
        shuffle=False,
    )

    model = ModulationCNN().to(
        device
    )

    loss_function = nn.CrossEntropyLoss()

    optimiser = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
    )

    epochs = 10

    for epoch in range(
        epochs
    ):

        model.train()

        running_loss = 0.0

        for inputs, labels in training_loader:

            inputs = inputs.to(
                device
            )

            labels = labels.to(
                device
            )

            optimiser.zero_grad()

            outputs = model(
                inputs
            )

            loss = loss_function(
                outputs,
                labels,
            )

            loss.backward()

            optimiser.step()

            running_loss += loss.item()

        training_accuracy = get_accuracy(
            model,
            training_loader,
            device,
        )

        validation_accuracy = get_accuracy(
            model,
            validation_loader,
            device,
        )

        print(
            "Epoch {}/{} | Loss: {:.4f} | Train: {:.2f}% | Validation: {:.2f}%".format(
                epoch + 1,
                epochs,
                running_loss / len(
                    training_loader
                ),
                training_accuracy,
                validation_accuracy,
            )
        )

    model_folder = (
        "raven/models/modulation"
    )

    if not os.path.exists(
        model_folder
    ):
        os.makedirs(
            model_folder
        )

    model_path = os.path.join(
        model_folder,
        "modulation_cnn_v1.pth",
    )

    torch.save(
        model.state_dict(),
        model_path,
    )

    print("")
    print(
        "Model saved to: {}".format(
            model_path
        )
    )


if __name__ == "__main__":
    train_model()