"""Background Roboflow inference worker for the RAVEN GUI."""

import os
import tempfile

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

        self.client = None
        self.busy = False


    def create_client(self):
        """Create the Roboflow client when it is first needed."""
        if self.client is not None:
            return

        api_key = os.environ.get("ROBOFLOW_API_KEY")

        if not api_key:
            raise RuntimeError(
                "ROBOFLOW_API_KEY is not set."
            )

        # Import here so starting the GUI is not delayed by the SDK
        from inference_sdk import InferenceHTTPClient

        self.client = InferenceHTTPClient(
            api_url="https://serverless.roboflow.com",
            api_key=api_key,
        )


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

            result = self.client.run_workflow(
                workspace_name=self.WORKSPACE_NAME,
                workflow_id=self.WORKFLOW_ID,
                images={
                    "image": temporary_path,
                },
                use_cache=False,
            )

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