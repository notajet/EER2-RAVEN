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
    "raven_yolo11n_v3_fp16.engine",
)

INPUT_SIZE = 640

# Confirm this order against data.yaml.
CLASS_NAMES = {
    0: "Bluetooth", #Wi-Fi Band
    1: "Wi-Fi Band", #Bluetooth
}


def get_resize_filter():
    """Return the best available Pillow resize filter."""

    if hasattr(Image, "Resampling"):
        return Image.Resampling.BILINEAR

    return Image.BILINEAR


def letterbox_image(image, target_size):
    """
    Resize an image using Ultralytics-style letterboxing.

    The aspect ratio is preserved and unused space is padded using
    the standard Ultralytics value of 114.
    """

    original_width, original_height = image.size

    scale = min(
        float(target_size) / float(original_width),
        float(target_size) / float(original_height),
    )

    resized_width = int(
        round(original_width * scale)
    )

    resized_height = int(
        round(original_height * scale)
    )

    resized_image = image.resize(
        (resized_width, resized_height),
        get_resize_filter(),
    )

    horizontal_padding = (
        target_size - resized_width
    ) / 2.0

    vertical_padding = (
        target_size - resized_height
    ) / 2.0

    pad_left = int(
        round(horizontal_padding - 0.1)
    )

    pad_right = int(
        round(horizontal_padding + 0.1)
    )

    pad_top = int(
        round(vertical_padding - 0.1)
    )

    pad_bottom = int(
        round(vertical_padding + 0.1)
    )

    padded_image = Image.new(
        "RGB",
        (
            resized_width + pad_left + pad_right,
            resized_height + pad_top + pad_bottom,
        ),
        (114, 114, 114),
    )

    padded_image.paste(
        resized_image,
        (pad_left, pad_top),
    )

    return (
        padded_image,
        scale,
        pad_left,
        pad_top,
    )


def preprocess_image(image):
    """Convert a PIL image into a YOLO TensorRT input tensor."""

    letterboxed_image, scale, pad_x, pad_y = letterbox_image(
        image,
        INPUT_SIZE,
    )

    if letterboxed_image.size != (
        INPUT_SIZE,
        INPUT_SIZE,
    ):
        raise RuntimeError(
            "Letterboxed image has size {}, expected {}.".format(
                letterboxed_image.size,
                (INPUT_SIZE, INPUT_SIZE),
            )
        )

    image_array = np.asarray(
        letterboxed_image,
        dtype=np.float32,
    )

    # Convert 0-255 RGB values into 0-1 floating-point values.
    image_array /= 255.0

    # Convert HWC RGB into CHW RGB.
    image_array = np.transpose(
        image_array,
        (2, 0, 1),
    )

    # Add batch dimension.
    image_array = np.expand_dims(
        image_array,
        axis=0,
    )

    return (
        np.ascontiguousarray(image_array),
        letterboxed_image,
        scale,
        pad_x,
        pad_y,
    )


def xywh_to_xyxy(boxes):
    """Convert centre-width-height boxes into corner coordinates."""

    converted = np.empty_like(
        boxes
    )

    converted[:, 0] = (
        boxes[:, 0]
        - boxes[:, 2] / 2.0
    )

    converted[:, 1] = (
        boxes[:, 1]
        - boxes[:, 3] / 2.0
    )

    converted[:, 2] = (
        boxes[:, 0]
        + boxes[:, 2] / 2.0
    )

    converted[:, 3] = (
        boxes[:, 1]
        + boxes[:, 3] / 2.0
    )

    return converted


def calculate_iou(reference_box, candidate_boxes):
    """Calculate IoU between one box and an array of boxes."""

    if candidate_boxes.shape[0] == 0:
        return np.empty(
            (0,),
            dtype=np.float32,
        )

    intersection_x1 = np.maximum(
        reference_box[0],
        candidate_boxes[:, 0],
    )

    intersection_y1 = np.maximum(
        reference_box[1],
        candidate_boxes[:, 1],
    )

    intersection_x2 = np.minimum(
        reference_box[2],
        candidate_boxes[:, 2],
    )

    intersection_y2 = np.minimum(
        reference_box[3],
        candidate_boxes[:, 3],
    )

    intersection_width = np.maximum(
        0.0,
        intersection_x2 - intersection_x1,
    )

    intersection_height = np.maximum(
        0.0,
        intersection_y2 - intersection_y1,
    )

    intersection_area = (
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
        candidate_boxes[:, 2]
        - candidate_boxes[:, 0],
    )

    candidate_heights = np.maximum(
        0.0,
        candidate_boxes[:, 3]
        - candidate_boxes[:, 1],
    )

    candidate_areas = (
        candidate_widths
        * candidate_heights
    )

    union_area = (
        reference_area
        + candidate_areas
        - intersection_area
    )

    return (
        intersection_area
        / np.maximum(union_area, 1e-9)
    )


def non_maximum_suppression(
    boxes,
    scores,
    class_ids,
    iou_threshold,
):
    """Apply class-aware non-maximum suppression."""

    kept_indices = []

    for class_id in np.unique(class_ids):
        class_indices = np.where(
            class_ids == class_id
        )[0]

        class_scores = scores[
            class_indices
        ]

        ordered_indices = class_indices[
            np.argsort(class_scores)[::-1]
        ]

        while ordered_indices.size > 0:
            current_index = int(
                ordered_indices[0]
            )

            kept_indices.append(
                current_index
            )

            if ordered_indices.size == 1:
                break

            remaining_indices = (
                ordered_indices[1:]
            )

            overlap_values = calculate_iou(
                boxes[current_index],
                boxes[remaining_indices],
            )

            ordered_indices = remaining_indices[
                overlap_values <= iou_threshold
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
    confidence_threshold,
    iou_threshold,
    minimum_box_width,
):
    """Decode an Ultralytics YOLO11 ONNX output tensor."""

    predictions = np.squeeze(
        raw_output
    )

    print(
        "Squeezed output shape:",
        predictions.shape,
    )

    if predictions.ndim != 2:
        raise RuntimeError(
            "Expected a two-dimensional output after squeeze, "
            "but received {}.".format(
                predictions.shape
            )
        )

    # Standard Ultralytics output:
    # (4 + class_count, candidate_count).
    if predictions.shape[0] < predictions.shape[1]:
        predictions = predictions.T

    print(
        "Candidate matrix shape:",
        predictions.shape,
    )

    expected_columns = (
        4 + len(CLASS_NAMES)
    )

    if predictions.shape[1] != expected_columns:
        raise RuntimeError(
            "Expected {} columns for four box values and {} classes, "
            "but received shape {}.".format(
                expected_columns,
                len(CLASS_NAMES),
                predictions.shape,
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

    confidence_mask = (
        confidence_scores
        >= confidence_threshold
    )

    boxes_xywh = boxes_xywh[
        confidence_mask
    ]

    confidence_scores = confidence_scores[
        confidence_mask
    ]

    class_ids = class_ids[
        confidence_mask
    ]

    print(
        "Candidates above confidence threshold:",
        boxes_xywh.shape[0],
    )

    if boxes_xywh.shape[0] == 0:
        return []

    boxes = xywh_to_xyxy(
        boxes_xywh
    )

    # Remove letterbox padding.
    boxes[:, [0, 2]] -= float(
        pad_x
    )

    boxes[:, [1, 3]] -= float(
        pad_y
    )

    # Convert model coordinates back into source-image coordinates.
    boxes /= float(
        scale
    )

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

    box_widths = (
        boxes[:, 2]
        - boxes[:, 0]
    )

    box_heights = (
        boxes[:, 3]
        - boxes[:, 1]
    )

    valid_box_mask = (
        (box_widths > 1.0)
        & (box_heights > 1.0)
    )

    # This is disabled when minimum_box_width is zero.
    if minimum_box_width > 0.0:
        valid_box_mask &= (
            box_widths
            >= minimum_box_width
        )

    boxes = boxes[
        valid_box_mask
    ]

    confidence_scores = confidence_scores[
        valid_box_mask
    ]

    class_ids = class_ids[
        valid_box_mask
    ]

    if boxes.shape[0] == 0:
        return []

    kept_indices = non_maximum_suppression(
        boxes,
        confidence_scores,
        class_ids,
        iou_threshold,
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
    """Draw a thick rectangle on older Pillow versions."""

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


def get_class_colour(class_id):
    """Return a drawing colour for each detection class."""

    colours = {
        0: (255, 0, 0),
        1: (0, 255, 255),
    }

    return colours.get(
        class_id,
        (255, 255, 0),
    )


def draw_detections(image, detections):
    """Draw detections onto the original image."""

    output_image = image.copy()
    draw = ImageDraw.Draw(
        output_image
    )

    for detection in detections:
        class_id = detection[
            "class_id"
        ]

        confidence = detection[
            "confidence"
        ]

        x1, y1, x2, y2 = [
            int(round(value))
            for value in detection["box"]
        ]

        x1 = max(
            0,
            min(
                x1,
                output_image.width - 1,
            ),
        )

        y1 = max(
            0,
            min(
                y1,
                output_image.height - 1,
            ),
        )

        x2 = max(
            0,
            min(
                x2,
                output_image.width - 1,
            ),
        )

        y2 = max(
            0,
            min(
                y2,
                output_image.height - 1,
            ),
        )

        if x2 <= x1 or y2 <= y1:
            continue

        class_name = CLASS_NAMES.get(
            class_id,
            "Class {}".format(
                class_id
            ),
        )

        label = "{} {:.1f}%".format(
            class_name,
            confidence * 100.0,
        )

        box_colour = get_class_colour(
            class_id
        )

        draw_thick_rectangle(
            draw,
            (x1, y1, x2, y2),
            box_colour,
            3,
        )

        text_width = max(
            100,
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
            fill=(0, 0, 0),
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

        box_width = (
            detection["box"][2]
            - detection["box"][0]
        )

        print(
            "{}: {:.1f}% | width={:.1f}px | box={}".format(
                class_name,
                detection["confidence"] * 100.0,
                box_width,
                rounded_box,
            )
        )


def build_argument_parser():
    """Create the command-line argument parser."""

    parser = argparse.ArgumentParser(
        description=(
            "Run the RAVEN TensorRT detector "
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

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.50,
        help=(
            "Confidence threshold. "
            "Default: 0.50."
        ),
    )

    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help=(
            "Class-aware NMS IoU threshold. "
            "Default: 0.45."
        ),
    )

    parser.add_argument(
        "--minimum-width",
        type=float,
        default=0.0,
        help=(
            "Optional minimum detection width in source pixels. "
            "Default: 0, meaning disabled."
        ),
    )

    parser.add_argument(
        "--save-model-input",
        default="",
        help=(
            "Optional path used to save the exact "
            "640x640 image supplied to TensorRT."
        ),
    )

    return parser


def main():
    """Run TensorRT inference on one spectrogram image."""

    parser = build_argument_parser()
    arguments = parser.parse_args()

    if not 0.0 <= arguments.confidence <= 1.0:
        raise ValueError(
            "Confidence must be between 0 and 1."
        )

    if not 0.0 <= arguments.iou <= 1.0:
        raise ValueError(
            "IoU must be between 0 and 1."
        )

    if arguments.minimum_width < 0.0:
        raise ValueError(
            "Minimum width cannot be negative."
        )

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

    (
        input_tensor,
        model_input_image,
        scale,
        pad_x,
        pad_y,
    ) = preprocess_image(
        original_image
    )

    print(
        "Letterbox scale: {:.6f}".format(
            scale
        )
    )

    print(
        "Letterbox padding: x={}, y={}".format(
            pad_x,
            pad_y,
        )
    )

    if arguments.save_model_input:
        model_input_image.save(
            arguments.save_model_input
        )

        print(
            "Saved exact model input to: {}".format(
                arguments.save_model_input
            )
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
        arguments.confidence,
        arguments.iou,
        arguments.minimum_width,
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