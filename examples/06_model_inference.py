"""Run the RAVEN Roboflow workflow on a spectrogram image."""

import argparse
import json
import os
from pathlib import Path

from inference_sdk import InferenceHTTPClient
from PIL import Image, ImageDraw, ImageFont


WORKSPACE_NAME = "egh455-vbb5h"
WORKFLOW_ID = "spectrum-vspectrum-6sh0m-2-rfdetr-small-t1-logic"


def parse_arguments():
    """Read command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Run the trained RAVEN Wi-Fi detector "
            "on a spectrogram image."
        )
    )

    parser.add_argument(
        "image",
        type=Path,
        help="Path to the spectrogram PNG image.",
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.50,
        help="Minimum displayed confidence between 0.0 and 1.0.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("prediction.png"),
        help="Path for the annotated output image.",
    )

    parser.add_argument(
        "--json-output",
        type=Path,
        default=Path("prediction.json"),
        help="Path for the raw workflow result.",
    )

    return parser.parse_args()


def find_predictions(value):
    """Find the predictions list inside a workflow response."""

    if isinstance(value, dict):
        predictions = value.get("predictions")

        if isinstance(predictions, list):
            return predictions

        for child_value in value.values():
            result = find_predictions(child_value)

            if result is not None:
                return result

    elif isinstance(value, list):
        for item in value:
            result = find_predictions(item)

            if result is not None:
                return result

    return None


def get_font():
    """Load a suitable label font."""

    possible_fonts = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]

    for font_path in possible_fonts:
        try:
            return ImageFont.truetype(font_path, 16)
        except OSError:
            continue

    return ImageFont.load_default()


def draw_predictions(
    image_path,
    predictions,
    confidence_threshold,
    output_path,
):
    """Draw detection boxes onto the source image."""

    image = Image.open(str(image_path)).convert("RGB")
    drawing = ImageDraw.Draw(image)
    font = get_font()

    accepted_predictions = []

    for prediction in predictions:
        confidence = float(
            prediction.get("confidence", 0.0)
        )

        if confidence < confidence_threshold:
            continue

        centre_x = float(prediction["x"])
        centre_y = float(prediction["y"])
        width = float(prediction["width"])
        height = float(prediction["height"])

        left = centre_x - width / 2.0
        top = centre_y - height / 2.0
        right = centre_x + width / 2.0
        bottom = centre_y + height / 2.0

        class_name = prediction.get(
            "class",
            prediction.get("class_name", "signal"),
        )

        label = "{} {:.0%}".format(
            class_name,
            confidence,
        )

        drawing.rectangle(
            [left, top, right, bottom],
            outline="lime",
            width=3,
        )

        try:
            text_box = drawing.textbbox(
                (left, top),
                label,
                font=font,
            )

            label_width = text_box[2] - text_box[0]
            label_height = text_box[3] - text_box[1]

        except AttributeError:
            label_width, label_height = drawing.textsize(
                label,
                font=font,
            )

        label_top = max(
            0,
            top - label_height - 8,
        )

        drawing.rectangle(
            [
                left,
                label_top,
                left + label_width + 8,
                label_top + label_height + 6,
            ],
            fill="black",
        )

        drawing.text(
            (left + 4, label_top + 3),
            label,
            fill="lime",
            font=font,
        )

        accepted_predictions.append(
            {
                "class": class_name,
                "confidence": confidence,
                "x": centre_x,
                "y": centre_y,
                "width": width,
                "height": height,
            }
        )

    image.save(str(output_path))

    return accepted_predictions


def main():
    """Run the hosted workflow and save the results."""

    arguments = parse_arguments()

    if not arguments.image.exists():
        raise FileNotFoundError(
            "Image not found: {}".format(arguments.image)
        )

    if not 0.0 <= arguments.confidence <= 1.0:
        raise ValueError(
            "Confidence must be between 0.0 and 1.0."
        )

    api_key = os.environ.get("ROBOFLOW_API_KEY")

    if not api_key:
        raise RuntimeError(
            "ROBOFLOW_API_KEY is not set."
        )

    arguments.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    arguments.json_output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    client = InferenceHTTPClient(
        api_url="https://serverless.roboflow.com",
        api_key=api_key,
    )

    print("RAVEN RF Model Inference")
    print("------------------------")
    print("Workspace:", WORKSPACE_NAME)
    print("Workflow:", WORKFLOW_ID)
    print("Image:", arguments.image)
    print()

    result = client.run_workflow(
        workspace_name=WORKSPACE_NAME,
        workflow_id=WORKFLOW_ID,
        images={
            "image": str(arguments.image),
        },
        use_cache=True,
    )

    with arguments.json_output.open(
        "w",
        encoding="utf-8",
    ) as output_file:
        json.dump(
            result,
            output_file,
            indent=4,
        )

    predictions = find_predictions(result)

    if predictions is None:
        print("No prediction list was found in the workflow response.")
        print("Raw JSON result:", arguments.json_output)
        return

    accepted_predictions = draw_predictions(
        image_path=arguments.image,
        predictions=predictions,
        confidence_threshold=arguments.confidence,
        output_path=arguments.output,
    )

    print(
        "Workflow returned {} prediction(s).".format(
            len(predictions)
        )
    )

    print(
        "Predictions above {:.0%}: {}".format(
            arguments.confidence,
            len(accepted_predictions),
        )
    )

    for index, prediction in enumerate(
        accepted_predictions,
        start=1,
    ):
        print()
        print(
            "{}. {} - {:.1%}".format(
                index,
                prediction["class"],
                prediction["confidence"],
            )
        )

        print(
            "   Centre: ({:.1f}, {:.1f})".format(
                prediction["x"],
                prediction["y"],
            )
        )

        print(
            "   Size: {:.1f} x {:.1f}".format(
                prediction["width"],
                prediction["height"],
            )
        )

    print()
    print("Annotated image:", arguments.output)
    print("Raw JSON result:", arguments.json_output)


if __name__ == "__main__":
    main()