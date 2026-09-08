"""Background TensorRT inference worker for the RAVEN GUI."""

import os

import numpy as np
import pycuda.driver as cuda
from PIL import Image
from PyQt5.QtCore import QObject, pyqtSignal, pyqtSlot


class TensorRTWorker(QObject):
    """Run local TensorRT inference without blocking the GUI."""

    detections_ready = pyqtSignal(object)
    inference_error = pyqtSignal(str)
    inference_started = pyqtSignal()
    inference_finished = pyqtSignal()

    INPUT_SIZE = 640
    CONFIDENCE = 0.50
    IOU_THRESHOLD = 0.45

    CLASS_NAMES = {
        0: "Bluetooth",
        1: "Wi-Fi Band",
    }

    def __init__(self):
        """Initialize the TensorRT inference worker."""
        super().__init__()

        self.detector = None
        self.cuda_context = None
        self.busy = False


    def create_detector(self):
        """Create the CUDA context and load the TensorRT engine."""
        if self.detector is not None:
            return

        from inference.tensorrt_detector import TensorRTDetector

        project_root = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "..",
            )
        )

        engine_path = os.path.join(
            project_root,
            "raven",
            "models",
            "tensorrt",
            "raven_yolo11n_v3_fp16.engine",
        )

        cuda.init()

        self.cuda_context = cuda.Device(
            0
        ).make_context()

        try:
            self.detector = TensorRTDetector(
                engine_path
            )

        finally:
            self.cuda_context.pop()


    def preprocess(self, image_array):
        """Prepare a spectrogram image for YOLO11 inference."""
        image = Image.fromarray(
            image_array
        ).convert(
            "RGB"
        )

        original_width, original_height = image.size

        scale = min(
            float(self.INPUT_SIZE) / original_width,
            float(self.INPUT_SIZE) / original_height,
        )

        resized_width = int(
            round(
                original_width * scale
            )
        )

        resized_height = int(
            round(
                original_height * scale
            )
        )

        resized = image.resize(
            (
                resized_width,
                resized_height,
            ),
            Image.BILINEAR,
        )

        pad_x = (
            self.INPUT_SIZE - resized_width
        ) // 2

        pad_y = (
            self.INPUT_SIZE - resized_height
        ) // 2

        padded = Image.new(
            "RGB",
            (
                self.INPUT_SIZE,
                self.INPUT_SIZE,
            ),
            (
                114,
                114,
                114,
            ),
        )

        padded.paste(
            resized,
            (
                pad_x,
                pad_y,
            ),
        )

        tensor = np.asarray(
            padded,
            dtype=np.float32,
        )

        tensor /= 255.0

        tensor = np.transpose(
            tensor,
            (
                2,
                0,
                1,
            ),
        )

        tensor = np.expand_dims(
            tensor,
            axis=0,
        )

        return (
            np.ascontiguousarray(
                tensor
            ),
            scale,
            pad_x,
            pad_y,
        )


    @staticmethod
    def calculate_iou(box, boxes):
        """Calculate IoU between one box and several boxes."""
        if boxes.shape[0] == 0:
            return np.array([])

        x1 = np.maximum(
            box[0],
            boxes[:, 0],
        )

        y1 = np.maximum(
            box[1],
            boxes[:, 1],
        )

        x2 = np.minimum(
            box[2],
            boxes[:, 2],
        )

        y2 = np.minimum(
            box[3],
            boxes[:, 3],
        )

        intersection = (
            np.maximum(
                0,
                x2 - x1,
            )
            * np.maximum(
                0,
                y2 - y1,
            )
        )

        box_area = (
            (box[2] - box[0])
            * (box[3] - box[1])
        )

        areas = (
            (boxes[:, 2] - boxes[:, 0])
            * (boxes[:, 3] - boxes[:, 1])
        )

        return intersection / np.maximum(
            box_area + areas - intersection,
            1e-9,
        )


    def apply_nms(
        self,
        boxes,
        scores,
        class_ids,
    ):
        """Apply class-aware non-maximum suppression."""
        keep = []

        for class_id in np.unique(
            class_ids
        ):
            indices = np.where(
                class_ids == class_id
            )[0]

            indices = indices[
                np.argsort(
                    scores[indices]
                )[::-1]
            ]

            while len(indices) > 0:
                current = indices[0]

                keep.append(
                    current
                )

                if len(indices) == 1:
                    break

                remaining = indices[1:]

                iou = self.calculate_iou(
                    boxes[current],
                    boxes[remaining],
                )

                indices = remaining[
                    iou <= self.IOU_THRESHOLD
                ]

        return keep


    def decode(
        self,
        raw_output,
        image_width,
        image_height,
        scale,
        pad_x,
        pad_y,
    ):
        """Convert raw YOLO11 output into Roboflow-style predictions."""
        predictions = np.squeeze(
            raw_output
        )

        if predictions.shape[0] < predictions.shape[1]:
            predictions = predictions.T

        boxes = predictions[:, :4]
        class_scores = predictions[:, 4:]

        class_ids = np.argmax(
            class_scores,
            axis=1,
        )

        scores = np.max(
            class_scores,
            axis=1,
        )

        mask = (
            scores >= self.CONFIDENCE
        )

        boxes = boxes[mask]
        scores = scores[mask]
        class_ids = class_ids[mask]

        if len(boxes) == 0:
            return []

        xyxy = np.empty_like(
            boxes
        )

        xyxy[:, 0] = (
            boxes[:, 0]
            - boxes[:, 2] / 2.0
        )

        xyxy[:, 1] = (
            boxes[:, 1]
            - boxes[:, 3] / 2.0
        )

        xyxy[:, 2] = (
            boxes[:, 0]
            + boxes[:, 2] / 2.0
        )

        xyxy[:, 3] = (
            boxes[:, 1]
            + boxes[:, 3] / 2.0
        )

        xyxy[:, [0, 2]] -= pad_x
        xyxy[:, [1, 3]] -= pad_y

        xyxy /= scale

        xyxy[:, 0] = np.clip(
            xyxy[:, 0],
            0,
            image_width - 1,
        )

        xyxy[:, 1] = np.clip(
            xyxy[:, 1],
            0,
            image_height - 1,
        )

        xyxy[:, 2] = np.clip(
            xyxy[:, 2],
            0,
            image_width - 1,
        )

        xyxy[:, 3] = np.clip(
            xyxy[:, 3],
            0,
            image_height - 1,
        )

        keep = self.apply_nms(
            xyxy,
            scores,
            class_ids,
        )

        results = []

        for index in keep:
            x1, y1, x2, y2 = (
                xyxy[index]
            )

            results.append(
                {
                    "x": float(
                        (x1 + x2) / 2.0
                    ),
                    "y": float(
                        (y1 + y2) / 2.0
                    ),
                    "width": float(
                        x2 - x1
                    ),
                    "height": float(
                        y2 - y1
                    ),
                    "confidence": float(
                        scores[index]
                    ),
                    "class": self.CLASS_NAMES.get(
                        int(
                            class_ids[index]
                        ),
                        "Unknown",
                    ),
                }
            )

        return results


    def infer_image(self, image_array):
        """Run TensorRT inference and return predictions."""
        self.create_detector()

        (
            input_tensor,
            scale,
            pad_x,
            pad_y,
        ) = self.preprocess(
            image_array
        )

        self.cuda_context.push()

        try:
            outputs = self.detector.infer_raw(
                input_tensor
            )

        finally:
            self.cuda_context.pop()

        return self.decode(
            outputs[0],
            image_array.shape[1],
            image_array.shape[0],
            scale,
            pad_x,
            pad_y,
        )


    @pyqtSlot(object)
    def run_inference(self, request):
        """Run local TensorRT inference on one spectrogram image."""
        if self.busy:
            return

        self.busy = True
        self.inference_started.emit()

        try:
            image_array = request[
                "image"
            ]

            predictions = self.infer_image(
                image_array
            )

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

            self.detections_ready.emit(
                response
            )

        except Exception as error:
            self.inference_error.emit(
                str(error)
            )

        finally:
            self.busy = False
            self.inference_finished.emit()


    @pyqtSlot()
    def shutdown(self):
        """Release TensorRT and CUDA resources."""
        self.detector = None

        if self.cuda_context is not None:
            self.cuda_context.detach()
            self.cuda_context = None