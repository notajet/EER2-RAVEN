"""Run the local TensorRT detector on one real spectrogram image."""

from __future__ import print_function

import argparse
import os
import sys

import numpy as np
from PIL import Image, ImageDraw


PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
    )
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

# Start with a higher threshold to reduce weak duplicate detections.
CONFIDENCE_THRESHOLD = 0.80
IOU_THRESHOLD = 0.45

# Confirm this order against the names entry in data.yaml.
CLASS_NAMES = {
    0: "Wi-Fi Band",
    1: "Bluetooth",
}


def letterbox_image(image, target_size):
    """Resize while preserving aspect ratio and adding square padding."""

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

    # Convert HWC RGB into CHW RGB.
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

    if candidate_boxes.shape[0] == 0:
        return np.empty((0,), dtype=np.float32)

    x1 = np.maximum(
        reference_box[0],
        candidate_boxes[:, 0],
    )

    y1 = np.maximum(
        reference_box[1],
        candidate_boxes[:, 1],
    )

    x2 = np.minimum(
        reference_box[2],
        candidate_boxes[:, 2],
    )

    y2 = np.minimum(
        reference_box[3],
        candidate_boxes[:, 3],
    )

    intersection_width = np.maximum(
        0.0,
        x2 - x1,
    )

    intersection_height = np.maximum(
        0.0,
        y2 - y1,
    )

    intersection = (
        intersection_width
        * intersection_height
    )

    reference_width = max(
        0.0,
        reference_box[2] - reference_box[0],
    )

    reference_height = max(
        0.0,
        reference_box[3] - reference_box[1],
    )

    reference_area = (
        reference_width
        * reference_height
    )

    candidate_widths = np.maximum(
        0.0,
        candidate_boxes[:, 2] - candidate_boxes[:, 0],
    )

    candidate_heights = np.maximum(
        0.0,
        candidate_boxes[:, 3] - candidate_boxes[:, 1],
    )

    candidate_areas = (
        candidate_widths
        * candidate_heights
    )

    union = (
        reference_area
        + candidate_areas
        - intersection
    )

    return (
        intersection
        / np.maximum(union, 1e-9)
    )


def non_maximum_suppression(
    boxes,
    scores,
    class_ids,
):
    """Apply class-aware non-maximum suppression."""

    kept_indices = []

    for class_id in np.unique(class_ids):
        class_indices = np.where(
            class_ids == class_id
        )[0]

        class_scores = scores[class_indices]

        order = class_indices[
            np.argsort(class_scores)[::-1]
        ]

        while order.size > 0:
            current_index = int(order[0])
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

    kept_indices.sort(
        key=lambda index: scores[index],
        reverse=True,
    )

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

    print(
        "Squeezed output shape:",
        predictions.shape,
    )

    if predictions.ndim != 2:
        raise RuntimeError(
            "Expected a two-dimensional YOLO output after squeeze, "
            "but received {}.".format(
                predictions.shape
            )
        )

    # Ultralytics output normally has shape:
    # (4 + number_of_classes, candidate_count).
    if predictions.shape[0] < predictions.shape[1]:
        predictions = predictions.T

    print(
        "Candidate matrix shape:",
        predictions.shape,
    )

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

    valid_mask = (
        confidence_scores
        >= CONFIDENCE_THRESHOLD
    )

    boxes_xywh = boxes_xywh[valid_mask]
    confidence_scores = confidence_scores[valid_mask]
    class_ids = class_ids[valid_mask]

    if boxes_xywh.shape[0] == 0:
        return []

    boxes = xywh_to_xyxy(
        boxes_xywh
    )

    # Remove letterbox padding.
    boxes[:, [0, 2]] -= float(pad_x)
    boxes[:, [1, 3]] -= float(pad_y)

    # Map from model coordinates back to the source image.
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

    # Remove invalid or collapsed boxes.
    box_widths = boxes[:, 2] - boxes[:, 0]
    box_heights = boxes[:, 3] - boxes[:, 1]

    valid_box_mask = (
        (box_widths > 1.0)
        & (box_heights > 1.0)
    )

    boxes = boxes[valid_box_mask]
    confidence_scores = confidence_scores[valid_box_mask]
    class_ids = class_ids[valid_box_mask]

    if boxes.shape[0] == 0:
        return []

    kept_indices = non_maximum_suppression(
        boxes,
        confidence_scores,
        class_ids,
    )

    detections = []

    for index in kept_indices:
        detections.append(
            {
                "class_id": int(
                    class_ids[index]
                ),
                "confidence": float(
                    confidence_scores[index]
                ),
                "box": boxes[index].tolist(),
            }
        )

    return detections


def draw_thick_rectangle(
    draw,
    box,
    colour,
    thickness,
):
    """Draw a thick rectangle without using Pillow's width argument."""

    x1, y1, x2, y2 = box

    for offset in range(thickness):
        left = x1 + offset
        top = y1 + offset
        right = x2 - offset
        bottom = y2 - offset

        if left >= right or top >= bottom:
            break

        draw.rectangle(
            (
                left,
                top,
                right,
                bottom,
            ),
            outline=colour,
        )


def draw_detections(image, detections):
    """Draw detections onto the original image."""

    output_image = image.copy()
    draw = ImageDraw.Draw(output_image)

    for detection in detections:
        class_id = detection["class_id"]
        confidence = detection["confidence"]

        x1, y1, x2, y2 = [
            int(round(value))
            for value in detection["box"]
        ]

        x1 = max(
            0,
            min(x1, output_image.width - 1),
        )

        y1 = max(
            0,
            min(y1, output_image.height - 1),
        )

        x2 = max(
            0,
            min(x2, output_image.width - 1),
        )

        y2 = max(
            0,
            min(y2, output_image.height - 1),
        )

        if x2 <= x1 or y2 <= y1:
            continue

        class_name = CLASS_NAMES.get(
            class_id,
            "Class {}".format(class_id),
        )

        label = "{} {:.1f}%".format(
            class_name,
            confidence * 100.0,
        )

        box_colour = (255, 0, 0)

        draw_thick_rectangle(
            draw,
            (x1, y1, x2, y2),
            box_colour,
            3,
        )

        text_width = max(
            110,
            len(label) * 7,
        )

        label_left = x1
        label_top = max(
            0,
            y1 - 18,
        )

        label_right = min(
            output_image.width - 1,
            x1 + text_width,
        )

        label_bottom = min(
            output_image.height - 1,
            label_top + 18,
        )

        draw.rectangle(
            (
                label_left,
                label_top,
                label_right,
                label_bottom,
            ),
            fill=box_colour,
        )

        draw.text(
            (
                label_left + 3,
                label_top + 2,
            ),
            label,
            fill=(255, 255, 255),
        )

    return output_image


def print_detections(detections):
    """Print decoded detections to the terminal."""

    print("")
    print(
        "Detections:",
        len(detections),
    )

    for detection in detections:
        class_name = CLASS_NAMES.get(
            detection["class_id"],
            "Class {}".format(
                detection["class_id"]
            ),
        )

        rounded_box = [
            round(value, 1)
            for value in detection["box"]
        ]

        print(
            "{}: {:.1f}% | box={}".format(
                class_name,
                detection["confidence"] * 100.0,
                rounded_box,
            )
        )


def main():
    """Run TensorRT inference on one spectrogram image."""

    parser = argparse.ArgumentParser(
        description=(
            "Test the RAVEN TensorRT model "
            "on one spectrogram image."
        )
    )

    parser.add_argument(
        "image_path",
        help=(
            "Path to an individual "
            "spectrogram PNG or JPG."
        ),
    )

    parser.add_argument(
        "--output",
        default="tensorrt_prediction.png",
        help="Annotated output image path.",
    )

    arguments = parser.parse_args()

    if not os.path.isfile(
        arguments.image_path
    ):
        raise IOError(
            "Image was not found: {}".format(
                arguments.image_path
            )
        )

    if not os.path.isfile(
        ENGINE_PATH
    ):
        raise IOError(
            "TensorRT engine was not found: {}".format(
                ENGINE_PATH
            )
        )

    print("Loading TensorRT engine:")
    print(ENGINE_PATH)

    detector = TensorRTDetector(
        ENGINE_PATH
    )

    print(
        "Engine input shape:",
        detector.get_input_shape(),
    )

    print(
        "Engine output shapes:",
        detector.get_output_shapes(),
    )

    original_image = Image.open(
        arguments.image_path
    ).convert("RGB")

    print(
        "Source image size:",
        original_image.size,
    )

    input_tensor, scale, pad_x, pad_y = preprocess_image(
        original_image
    )

    raw_outputs = detector.infer_raw(
        input_tensor
    )

    if len(raw_outputs) == 0:
        raise RuntimeError(
            "TensorRT returned no output tensors."
        )

    for output_index, output in enumerate(
        raw_outputs
    ):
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

    print_detections(
        detections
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