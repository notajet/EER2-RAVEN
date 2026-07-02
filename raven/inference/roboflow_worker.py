"""Background Roboflow inference worker for the RAVEN GUI."""

import base64
import os
import tempfile

import requests
# from PIL import Image
from PyQt5.QtCore import QObject, pyqtSignal, pyqtSlot


class RoboflowWorker(QObject):
    """Run Roboflow inference without blocking the GUI."""

    detections_ready = pyqtSignal(object)
    inference_error = pyqtSignal(str)
    inference_started = pyqtSignal()
    inference_finished = pyqtSignal()

    WORKSPACE_NAME = "egh455-vbb5h"
    WORKFLOW_ID = (
        "spectrum-vspectrum-6sh0m-2-rfdetr-small-t1-logic"
    )

    def __init__(self):
        """Initialize the Roboflow inference worker."""
        super().__init__()

        self.api_key = None
        self.busy = False


    def create_client(self):
        """Load the Roboflow API key when it is first needed."""
        if self.api_key is not None:
            return

        api_key = os.environ.get("ROBOFLOW_API_KEY")

        if not api_key:
            raise RuntimeError(
                "ROBOFLOW_API_KEY is not set."
            )

        self.api_key = api_key


    @staticmethod
    def find_predictions(value):
        """Find the predictions list inside a workflow response."""
        if isinstance(value, dict):
            predictions = value.get("predictions")

            if isinstance(predictions, list):
                return predictions

            for child_value in value.values():
                result = RoboflowWorker.find_predictions(
                    child_value
                )

                if result is not None:
                    return result

        elif isinstance(value, list):
            for item in value:
                result = RoboflowWorker.find_predictions(
                    item
                )

                if result is not None:
                    return result

        return None


    @pyqtSlot(object)
    def run_inference(self, request):
        """Run the Roboflow workflow on one spectrogram image."""
        if self.busy:
            return

        self.busy = True
        self.inference_started.emit()

        temporary_path = None

        try:
            from PIL import Image

            self.create_client()

            image_array = request["image"]

            with tempfile.NamedTemporaryFile(
                suffix=".png",
                delete=False,
            ) as temporary_file:
                temporary_path = temporary_file.name

            Image.fromarray(
                image_array
            ).save(
                temporary_path
            )

            with open(
                temporary_path,
                "rb",
            ) as image_file:
                encoded_image = base64.b64encode(
                    image_file.read()
                ).decode("utf-8")

            workflow_url = (
                "https://serverless.roboflow.com/"
                "{}/workflows/{}"
            ).format(
                self.WORKSPACE_NAME,
                self.WORKFLOW_ID,
            )

            workflow_request = {
                "api_key": self.api_key,
                "inputs": {
                    "image": {
                        "type": "base64",
                        "value": encoded_image,
                    }
                },
                "use_cache": False,
            }

            http_response = requests.post(
                workflow_url,
                json=workflow_request,
                timeout=60,
            )

            if not http_response.ok:
                raise RuntimeError(
                    "Roboflow returned HTTP {}: {}".format(
                        http_response.status_code,
                        http_response.text,
                    )
                )

            result = http_response.json()

            predictions = self.find_predictions(
                result
            )

            if predictions is None:
                predictions = []

            response = {
                "predictions": predictions,
                "start_frequency_mhz": request[
                    "start_frequency_mhz"
                ],
                "stop_frequency_mhz": request[
                    "stop_frequency_mhz"
                ],
                "image_width": image_array.shape[1],
            }

            self.detections_ready.emit(response)

        except Exception as error:
            self.inference_error.emit(
                str(error)
            )

        finally:
            if temporary_path is not None:
                try:
                    os.remove(temporary_path)
                except OSError:
                    pass

            self.busy = False
            self.inference_finished.emit()