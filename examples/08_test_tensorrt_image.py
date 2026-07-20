"""Run the local TensorRT detector on one real spectrogram image."""

from __future__ import print_function

import argparse
import os
import sys

import numpy as np
from PIL import Image, ImageDraw


PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


from raven.inference.tensorrt_detector import TensorRTDetector


ENGINE_PATH = os.path.join(
    PROJECT_ROOT,
    "raven",
    "models",
    "tensorrt",
    "raven_yolo11s_fp16.engine",
)

INPUT_SIZE = 640
CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45

# Replace these if the class order in data.yaml is different.
CLASS_NAMES = {
    1: "Bluetooth",
    0: "Wi-Fi Band",
}


def letterbox_image(image, target_size):
    """Resize an image while preserving aspect ratio and adding padding."""

    original_width, original_height = image.size

    scale = min(
        float(target_size) / float(original_width),
        float(target_size) / float(original_height),
    )

    resized_width = int(round(original_width * scale))
    resized_height = int(round(original_height * scale))

    resized_image = image.resize(
        (resized_width, resized_height),
        Image.BILINEAR,
    )

    padded_image = Image.new(
        "RGB",
        (target_size, target_size),
        (114, 114, 114),
    )

    pad_x = (target_size - resized_width) // 2
    pad_y = (target_size - resized_height) // 2

    padded_image.paste(
        resized_image,
        (pad_x, pad_y),
    )

    return padded_image, scale, pad_x, pad_y


def preprocess_image(image):
    """Convert a PIL image into a YOLO TensorRT input tensor."""

    letterboxed_image, scale, pad_x, pad_y = letterbox_image(
        image,
        INPUT_SIZE,
    )

    image_array = np.asarray(
        letterboxed_image,
        dtype=np.float32,
    )

    image_array /= 255.0

    # HWC RGB -> CHW RGB
    image_array = np.transpose(
        image_array,
        (2, 0, 1),
    )

    image_array = np.expand_dims(
        image_array,
        axis=0,
    )

    return (
        np.ascontiguousarray(image_array),
        scale,
        pad_x,
        pad_y,
    )


def xywh_to_xyxy(boxes):
    """Convert centre-width-height boxes into corner coordinates."""

    converted = np.empty_like(boxes)

    converted[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
    converted[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
    converted[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
    converted[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0

    return converted


def calculate_iou(reference_box, candidate_boxes):
    """Calculate IoU between one box and an array of boxes."""

    x1 = np.maximum(reference_box[0], candidate_boxes[:, 0])
    y1 = np.maximum(reference_box[1], candidate_boxes[:, 1])
    x2 = np.minimum(reference_box[2], candidate_boxes[:, 2])
    y2 = np.minimum(reference_box[3], candidate_boxes[:, 3])

    intersection_width = np.maximum(0.0, x2 - x1)
    intersection_height = np.maximum(0.0, y2 - y1)

    intersection = intersection_width * intersection_height

    reference_area = (
        max(0.0, reference_box[2] - reference_box[0])
        * max(0.0, reference_box[3] - reference_box[1])
    )

    candidate_areas = (
        np.maximum(0.0, candidate_boxes[:, 2] - candidate_boxes[:, 0])
        * np.maximum(0.0, candidate_boxes[:, 3] - candidate_boxes[:, 1])
    )

    union = reference_area + candidate_areas - intersection

    return intersection / np.maximum(union, 1e-9)


def non_maximum_suppression(boxes, scores, class_ids):
    """Apply class-aware non-maximum suppression."""

    kept_indices = []

    for class_id in np.unique(class_ids):
        class_indices = np.where(class_ids == class_id)[0]

        class_scores = scores[class_indices]
        order = class_indices[np.argsort(class_scores)[::-1]]

        while order.size > 0:
            current_index = order[0]
            kept_indices.append(current_index)

            if order.size == 1:
                break

            remaining_indices = order[1:]

            ious = calculate_iou(
                boxes[current_index],
                boxes[remaining_indices],
            )

            order = remaining_indices[
                ious <= IOU_THRESHOLD
            ]

    return kept_indices


def decode_yolo_output(
    raw_output,
    original_width,
    original_height,
    scale,
    pad_x,
    pad_y,
):
    """Decode a standard Ultralytics YOLO11 ONNX output."""

    predictions = np.squeeze(raw_output)

    print("Squeezed output shape:", predictions.shape)

    if predictions.ndim != 2:
        raise RuntimeError(
            "Expected a two-dimensional YOLO output after squeeze, got {}."
            .format(predictions.shape)
        )

    # Typical Ultralytics output is (4 + classes, candidate_count).
    if predictions.shape[0] < predictions.shape[1]:
        predictions = predictions.T

    print("Candidate matrix shape:", predictions.shape)

    if predictions.shape[1] < 5:
        raise RuntimeError(
            "Unexpected YOLO output shape: {}".format(
                predictions.shape
            )
        )

    boxes_xywh = predictions[:, :4]
    class_scores = predictions[:, 4:]

    class_ids = np.argmax(
        class_scores,
        axis=1,
    )

    confidence_scores = np.max(
        class_scores,
        axis=1,
    )

    valid_mask = confidence_scores >= CONFIDENCE_THRESHOLD

    boxes_xywh = boxes_xywh[valid_mask]
    confidence_scores = confidence_scores[valid_mask]
    class_ids = class_ids[valid_mask]

    if boxes_xywh.shape[0] == 0:
        return []

    boxes = xywh_to_xyxy(boxes_xywh)

    # Remove letterbox padding and map back to the original image.
    boxes[:, [0, 2]] -= float(pad_x)
    boxes[:, [1, 3]] -= float(pad_y)
    boxes /= float(scale)

    boxes[:, 0] = np.clip(
        boxes[:, 0],
        0,
        original_width - 1,
    )
    boxes[:, 1] = np.clip(
        boxes[:, 1],
        0,
        original_height - 1,
    )
    boxes[:, 2] = np.clip(
        boxes[:, 2],
        0,
        original_width - 1,
    )
    boxes[:, 3] = np.clip(
        boxes[:, 3],
        0,
        original_height - 1,
    )

    kept_indices = non_maximum_suppression(
        boxes,
        confidence_scores,
        class_ids,
    )

    detections = []

    for index in kept_indices:
        detections.append(
            {
                "class_id": int(class_ids[index]),
                "confidence": float(confidence_scores[index]),
                "box": boxes[index].tolist(),
            }
        )

    return detections


def draw_detections(image, detections):
    """Draw detections onto the original image."""

    output_image = image.copy()
    draw = ImageDraw.Draw(output_image)

    for detection in detections:
        class_id = detection["class_id"]
        confidence = detection["confidence"]
        box = detection["box"]

        x1, y1, x2, y2 = [
            int(round(value))
            for value in box
        ]

        class_name = CLASS_NAMES.get(
            class_id,
            "Class {}".format(class_id),
        )

        label = "{} {:.1f}%".format(
            class_name,
            confidence * 100.0,
        )

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=(255, 0, 0),
            width=3,
        )

        text_width = max(110, len(label) * 7)

        for offset in range(3):
            draw.rectangle(
                (
                    x1 + offset,
                    y1 + offset,
                    x2 - offset,
                    y2 - offset,
                ),
                outline=(255, 0, 0),
            )

        draw.text(
            (x1 + 3, max(0, y1 - 16)),
            label,
            fill=(255, 255, 255),
        )

    return output_image


def main():
    parser = argparse.ArgumentParser(
        description="Test the RAVEN TensorRT model on one spectrogram."
    )

    parser.add_argument(
        "image_path",
        help="Path to an individual spectrogram PNG or JPG.",
    )

    parser.add_argument(
        "--output",
        default="tensorrt_prediction.png",
        help="Annotated output image path.",
    )

    arguments = parser.parse_args()

    if not os.path.isfile(arguments.image_path):
        raise IOError(
            "Image was not found: {}".format(
                arguments.image_path
            )
        )

    print("Loading TensorRT engine:")
    print(ENGINE_PATH)

    detector = TensorRTDetector(
        ENGINE_PATH
    )

    print("Engine input shape:", detector.get_input_shape())
    print("Engine output shapes:", detector.get_output_shapes())

    original_image = Image.open(
        arguments.image_path
    ).convert("RGB")

    input_tensor, scale, pad_x, pad_y = preprocess_image(
        original_image
    )

    raw_outputs = detector.infer_raw(
        input_tensor
    )

    for output_index, output in enumerate(raw_outputs):
        print(
            "Raw output {} shape: {}".format(
                output_index,
                output.shape,
            )
        )

        print(
            "Raw output {} range: {:.6f} to {:.6f}".format(
                output_index,
                float(np.min(output)),
                float(np.max(output)),
            )
        )

    detections = decode_yolo_output(
        raw_outputs[0],
        original_image.width,
        original_image.height,
        scale,
        pad_x,
        pad_y,
    )

    print("")
    print("Detections:", len(detections))

    for detection in detections:
        class_name = CLASS_NAMES.get(
            detection["class_id"],
            "Class {}".format(detection["class_id"]),
        )

        print(
            "{}: {:.1f}% | box={}".format(
                class_name,
                detection["confidence"] * 100.0,
                [
                    round(value, 1)
                    for value in detection["box"]
                ],
            )
        )

    annotated_image = draw_detections(
        original_image,
        detections,
    )

    annotated_image.save(
        arguments.output
    )

    print("")
    print(
        "Saved annotated result to: {}".format(
            arguments.output
        )
    )


if __name__ == "__main__":
    main()