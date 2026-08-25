"""Stepped-frequency scan worker for the RAVEN wideband window."""

import json
import os
import time

import numpy as np

from PyQt5.QtCore import QObject, pyqtSignal, pyqtSlot

from radio.receiver import AirReceiver
from inference.spectrogram_buffer import SpectrogramBuffer
from inference.tensorrt_worker import TensorRTWorker


class SteppedScanWorker(QObject):
    """Run a stepped-frequency scan without blocking the GUI."""

    progress_updated = pyqtSignal(object)
    scan_finished = pyqtSignal(object)
    scan_error = pyqtSignal(str)

    def __init__(self):
        """Initialize the stepped-frequency scan worker."""
        super().__init__()

        self.stop_requested = False
        self.inference_worker = None


    def request_stop(self):
        """Request that the current scan stops safely."""
        self.stop_requested = True


    def build_scan_centres(
        self,
        start_frequency_mhz,
        stop_frequency_mhz,
        sample_rate_msps,
        step_size_mhz,
    ):
        """Return centre frequencies needed to cover the requested scan range."""
        half_span_mhz = sample_rate_msps / 2.0

        first_centre_mhz = (
            start_frequency_mhz
            + half_span_mhz
        )

        final_centre_mhz = (
            stop_frequency_mhz
            - half_span_mhz
        )

        if final_centre_mhz < first_centre_mhz:
            return [
                (
                    start_frequency_mhz
                    + stop_frequency_mhz
                )
                / 2.0
            ]

        centres = []
        centre_mhz = first_centre_mhz

        while centre_mhz <= final_centre_mhz:
            centres.append(
                centre_mhz
            )

            centre_mhz += step_size_mhz

        if centres[-1] < final_centre_mhz:
            centres.append(
                final_centre_mhz
            )

        return centres


    def capture_one_segment(
        self,
        centre_frequency_mhz,
        sample_rate_msps,
        frames_per_capture,
        settle_time_ms,
    ):
        """Capture one spectrogram segment at one centre frequency."""
        receiver = None

        try:
            receiver = AirReceiver(
                centre_frequency=centre_frequency_mhz * 1e6,
                sample_rate=sample_rate_msps * 1e6,
            )

            receiver.start()

            if settle_time_ms > 0:
                time.sleep(
                    settle_time_ms / 1000.0
                )

            captured_frames = []
            frequency_data = None

            for frame_number in range(
                frames_per_capture
            ):
                if self.stop_requested:
                    break

                frequency_data, power_data = (
                    receiver.get_spectrum()
                )

                if (
                    frequency_data is None
                    or power_data is None
                ):
                    continue

                captured_frames.append(
                    power_data.astype(
                        np.float32
                    )
                )

            if receiver is not None:
                receiver.stop()

            if len(captured_frames) == 0:
                return None

            spectrogram = np.vstack(
                captured_frames
            )

            return {
                "centre_frequency_mhz":
                    centre_frequency_mhz,
                "sample_rate_msps":
                    sample_rate_msps,
                "frequency_data":
                    frequency_data.astype(
                        np.float32
                    ),
                "spectrogram":
                    spectrogram,
            }

        except Exception as error:
            if receiver is not None:
                receiver.stop()

            raise error


    def analyse_segment(self, segment):
        """Run local TensorRT inference on one captured segment."""
        if self.inference_worker is None:
            self.inference_worker = TensorRTWorker()

        # Build the AI input through the same SpectrogramBuffer
        # pathway used by the normal continuous scan.
        spectrogram_buffer = SpectrogramBuffer(
            history_size=256,
            frequency_bins=128,
        )

        for power_frame in segment[
            "spectrogram"
        ]:
            spectrogram_buffer.create_frame(
                power_frame
            )

        model_image = (
            spectrogram_buffer.get_model_image()
        )

        if model_image is None:
            return []

        predictions = (
            self.inference_worker.infer_image(
                model_image
            )
        )

        start_frequency_mhz = float(
            segment[
                "frequency_data"
            ].min()
        )

        stop_frequency_mhz = float(
            segment[
                "frequency_data"
            ].max()
        )

        frequency_span_mhz = (
            stop_frequency_mhz
            - start_frequency_mhz
        )

        image_width = model_image.shape[1]

        detections = []

        for prediction in predictions:
            centre_frequency_mhz = (
                start_frequency_mhz
                + (
                    prediction["x"]
                    / float(image_width)
                )
                * frequency_span_mhz
            )

            bandwidth_mhz = (
                prediction["width"]
                / float(image_width)
            ) * frequency_span_mhz

            detections.append(
                {
                    "class":
                        prediction["class"],
                    "confidence":
                        prediction["confidence"],
                    "centre_frequency_mhz":
                        centre_frequency_mhz,
                    "bandwidth_mhz":
                        bandwidth_mhz,
                    "segment_centre_mhz":
                        segment[
                            "centre_frequency_mhz"
                        ],
                }
            )

        return detections


    def save_segment(
        self,
        segment,
        output_directory,
        segment_index,
    ):
        """Save one captured scan segment as NPY and JSON metadata."""
        centre_frequency_mhz = segment[
            "centre_frequency_mhz"
        ]

        base_name = (
            "segment_{:03d}_{:.1f}MHz"
        ).format(
            segment_index,
            centre_frequency_mhz,
        )

        array_path = os.path.join(
            output_directory,
            base_name + ".npy",
        )

        metadata_path = os.path.join(
            output_directory,
            base_name + ".json",
        )

        np.save(
            array_path,
            segment["spectrogram"],
        )

        metadata = {
            "segment_index":
                segment_index,
            "centre_frequency_mhz":
                centre_frequency_mhz,
            "sample_rate_msps":
                segment["sample_rate_msps"],
            "start_frequency_mhz":
                float(
                    segment[
                        "frequency_data"
                    ].min()
                ),
            "stop_frequency_mhz":
                float(
                    segment[
                        "frequency_data"
                    ].max()
                ),
            "frames":
                int(
                    segment[
                        "spectrogram"
                    ].shape[0]
                ),
            "frequency_bins":
                int(
                    segment[
                        "spectrogram"
                    ].shape[1]
                ),
            "array_path":
                array_path,
        }

        with open(
            metadata_path,
            "w",
        ) as metadata_file:
            json.dump(
                metadata,
                metadata_file,
                indent=4,
            )

        return {
            "array_path":
                array_path,
            "metadata_path":
                metadata_path,
            "metadata":
                metadata,
        }


    def stitch_segments(
        self,
        segments,
        output_directory,
        edge_trim_fraction=0.10,
    ):
        """Stitch captured spectrogram segments into one wideband image."""
        if len(segments) == 0:
            raise RuntimeError(
                "No segments were captured."
            )

        trimmed_segments = []
        frequency_spacing_values = []

        for segment in segments:
            spectrogram = segment[
                "spectrogram"
            ]

            frequency_data = segment[
                "frequency_data"
            ]

            bin_count = spectrogram.shape[1]

            trim_bins = int(
                bin_count
                * edge_trim_fraction
            )

            if trim_bins <= 0:
                left_bin = 0
                right_bin = bin_count

            else:
                left_bin = trim_bins
                right_bin = (
                    bin_count
                    - trim_bins
                )

            trimmed_spectrogram = (
                spectrogram[
                    :,
                    left_bin:right_bin,
                ]
            )

            trimmed_frequency_data = (
                frequency_data[
                    left_bin:right_bin
                ]
            )

            trimmed_segments.append(
                {
                    "spectrogram":
                        trimmed_spectrogram,
                    "frequency_data":
                        trimmed_frequency_data,
                }
            )

            if len(
                trimmed_frequency_data
            ) > 1:
                frequency_spacing_values.append(
                    float(
                        np.median(
                            np.diff(
                                trimmed_frequency_data
                            )
                        )
                    )
                )

        if len(
            frequency_spacing_values
        ) == 0:
            raise RuntimeError(
                "Could not calculate frequency spacing."
            )

        frequency_spacing_mhz = float(
            np.median(
                frequency_spacing_values
            )
        )

        stitched_start_mhz = min(
            float(
                segment[
                    "frequency_data"
                ].min()
            )
            for segment in trimmed_segments
        )

        stitched_stop_mhz = max(
            float(
                segment[
                    "frequency_data"
                ].max()
            )
            for segment in trimmed_segments
        )

        stitched_frequency_axis = np.arange(
            stitched_start_mhz,
            stitched_stop_mhz
            + frequency_spacing_mhz,
            frequency_spacing_mhz,
        )

        frame_count = max(
            segment[
                "spectrogram"
            ].shape[0]
            for segment in trimmed_segments
        )

        stitched_sum = np.zeros(
            (
                frame_count,
                len(
                    stitched_frequency_axis
                ),
            ),
            dtype=np.float32,
        )

        stitched_count = np.zeros(
            (
                frame_count,
                len(
                    stitched_frequency_axis
                ),
            ),
            dtype=np.float32,
        )

        for segment in trimmed_segments:
            spectrogram = segment[
                "spectrogram"
            ]

            frequency_data = segment[
                "frequency_data"
            ]

            for (
                local_bin,
                frequency_mhz,
            ) in enumerate(
                frequency_data
            ):
                global_bin = int(
                    round(
                        (
                            float(
                                frequency_mhz
                            )
                            - stitched_start_mhz
                        )
                        / frequency_spacing_mhz
                    )
                )

                if global_bin < 0:
                    continue

                if (
                    global_bin
                    >= len(
                        stitched_frequency_axis
                    )
                ):
                    continue

                frame_limit = (
                    spectrogram.shape[0]
                )

                stitched_sum[
                    :frame_limit,
                    global_bin,
                ] += spectrogram[
                    :frame_limit,
                    local_bin,
                ]

                stitched_count[
                    :frame_limit,
                    global_bin,
                ] += 1.0

        valid_bins = (
            stitched_count > 0
        )

        stitched_spectrogram = (
            np.zeros_like(
                stitched_sum
            )
        )

        stitched_spectrogram[
            valid_bins
        ] = (
            stitched_sum[
                valid_bins
            ]
            / stitched_count[
                valid_bins
            ]
        )

        if np.any(
            valid_bins
        ):
            fill_value = np.percentile(
                stitched_spectrogram[
                    valid_bins
                ],
                5,
            )

        else:
            fill_value = -150.0

        stitched_spectrogram[
            ~valid_bins
        ] = fill_value

        stitched_array_path = os.path.join(
            output_directory,
            "stitched_spectrogram.npy",
        )

        stitched_image_path = os.path.join(
            output_directory,
            "stitched_spectrogram.png",
        )

        stitched_metadata_path = os.path.join(
            output_directory,
            "stitched_metadata.json",
        )

        np.save(
            stitched_array_path,
            stitched_spectrogram,
        )

        self.save_stitched_image(
            stitched_spectrogram,
            stitched_image_path,
            stitched_start_mhz,
            stitched_stop_mhz,
        )

        metadata = {
            "stitched_start_frequency_mhz":
                stitched_start_mhz,
            "stitched_stop_frequency_mhz":
                stitched_stop_mhz,
            "frequency_spacing_mhz":
                frequency_spacing_mhz,
            "frame_count":
                int(
                    stitched_spectrogram.shape[
                        0
                    ]
                ),
            "frequency_bins":
                int(
                    stitched_spectrogram.shape[
                        1
                    ]
                ),
            "edge_trim_fraction":
                edge_trim_fraction,
            "array_path":
                stitched_array_path,
            "image_path":
                stitched_image_path,
        }

        with open(
            stitched_metadata_path,
            "w",
        ) as metadata_file:
            json.dump(
                metadata,
                metadata_file,
                indent=4,
            )

        return {
            "stitched_array_path":
                stitched_array_path,
            "stitched_image_path":
                stitched_image_path,
            "stitched_metadata_path":
                stitched_metadata_path,
            "metadata":
                metadata,
        }


    def save_stitched_image(
        self,
        stitched_spectrogram,
        output_path,
        start_frequency_mhz,
        stop_frequency_mhz,
    ):
        """Save the stitched spectrogram as a static PNG image."""
        from matplotlib.backends.backend_agg import (
            FigureCanvasAgg
        )

        from matplotlib.figure import Figure

        minimum_power = np.percentile(
            stitched_spectrogram,
            5,
        )

        maximum_power = np.percentile(
            stitched_spectrogram,
            99,
        )

        ###============================================
        # Create a display version so very wide scans do not create
        # an impractically large PNG.
        max_display_bins = 5000
        display_spectrogram = (
            stitched_spectrogram
        )

        if (
            stitched_spectrogram.shape[1]
            > max_display_bins
        ):
            decimation_factor = int(
                np.ceil(
                    stitched_spectrogram.shape[
                        1
                    ]
                    / max_display_bins
                )
            )

            display_spectrogram = (
                stitched_spectrogram[
                    :,
                    ::decimation_factor,
                ]
            )

        else:
            decimation_factor = 1
        ###============================================

        figure_width = max(
            14.0,
            display_spectrogram.shape[
                1
            ] / 120.0,
        )

        figure_height = 4.8

        figure = Figure(
            figsize=(
                figure_width,
                figure_height,
            ),
            facecolor="#05090d",
        )

        canvas = FigureCanvasAgg(
            figure
        )

        axis = figure.add_subplot(
            111
        )

        axis.set_facecolor(
            "#05090d"
        )

        axis.imshow(
            display_spectrogram,
            aspect="auto",
            origin="lower",
            cmap="inferno",
            vmin=minimum_power,
            vmax=maximum_power,
            extent=[
                start_frequency_mhz,
                stop_frequency_mhz,
                0,
                display_spectrogram.shape[
                    0
                ],
            ],
        )

        axis.set_title(
            "Stitched Wideband Spectrogram",
            color="#20b7e5",
        )

        axis.set_xlabel(
            "Frequency (MHz)",
            color="#fff0f0",
        )

        axis.set_ylabel(
            "Frames",
            color="#fff0f0",
        )

        axis.tick_params(
            colors="#fff0f0"
        )

        for spine in (
            axis.spines.values()
        ):
            spine.set_edgecolor(
                "#1fa8d1"
            )

        figure.subplots_adjust(
            left=0.055,
            right=0.995,
            top=0.90,
            bottom=0.16,
        )

        canvas.print_png(
            output_path
        )


    @pyqtSlot(object)
    def run_scan(self, settings):
        """Run the complete stepped-frequency scan."""
        self.stop_requested = False

        try:
            output_directory = settings[
                "output_directory"
            ]

            if not output_directory:
                output_directory = os.path.join(
                    os.getcwd(),
                    "wideband_scans",
                    time.strftime(
                        "%Y%m%d_%H%M%S"
                    ),
                )

            if not os.path.exists(
                output_directory
            ):
                os.makedirs(
                    output_directory
                )

            start_frequency_mhz = float(
                settings[
                    "start_frequency_mhz"
                ]
            )

            stop_frequency_mhz = float(
                settings[
                    "stop_frequency_mhz"
                ]
            )

            sample_rate_msps = float(
                settings[
                    "sample_rate_msps"
                ]
            )

            step_size_mhz = float(
                settings[
                    "step_size_mhz"
                ]
            )

            settle_time_ms = int(
                settings[
                    "settle_time_ms"
                ]
            )

            frames_per_capture = int(
                settings[
                    "frames_per_capture"
                ]
            )

            centres = self.build_scan_centres(
                start_frequency_mhz=
                    start_frequency_mhz,
                stop_frequency_mhz=
                    stop_frequency_mhz,
                sample_rate_msps=
                    sample_rate_msps,
                step_size_mhz=
                    step_size_mhz,
            )

            captured_segments = []
            saved_segments = []
            wideband_detections = []

            for (
                segment_index,
                centre_frequency_mhz,
            ) in enumerate(
                centres
            ):
                if self.stop_requested:
                    break

                self.progress_updated.emit(
                    {
                        "status":
                            "capturing",
                        "segment_index":
                            segment_index + 1,
                        "segment_count":
                            len(centres),
                        "centre_frequency_mhz":
                            centre_frequency_mhz,
                        "captured_count":
                            len(
                                captured_segments
                            ),
                        "detection_count":
                            len(
                                wideband_detections
                            ),
                        "output_directory":
                            output_directory,
                    }
                )

                segment = (
                    self.capture_one_segment(
                        centre_frequency_mhz=
                            centre_frequency_mhz,
                        sample_rate_msps=
                            sample_rate_msps,
                        frames_per_capture=
                            frames_per_capture,
                        settle_time_ms=
                            settle_time_ms,
                    )
                )

                if segment is None:
                    continue

                segment_detections = (
                    self.analyse_segment(
                        segment
                    )
                )

                wideband_detections.extend(
                    segment_detections
                )

                saved_segment = (
                    self.save_segment(
                        segment=segment,
                        output_directory=
                            output_directory,
                        segment_index=
                            segment_index,
                    )
                )

                captured_segments.append(
                    segment
                )

                saved_segments.append(
                    saved_segment
                )

                self.progress_updated.emit(
                    {
                        "status":
                            "capturing",
                        "segment_index":
                            segment_index + 1,
                        "segment_count":
                            len(centres),
                        "centre_frequency_mhz":
                            centre_frequency_mhz,
                        "captured_count":
                            len(
                                captured_segments
                            ),
                        "detection_count":
                            len(
                                wideband_detections
                            ),
                        "output_directory":
                            output_directory,
                    }
                )

            if self.stop_requested:
                self.scan_finished.emit(
                    {
                        "status":
                            "stopped",
                        "captured_count":
                            len(
                                captured_segments
                            ),
                        "detection_count":
                            len(
                                wideband_detections
                            ),
                        "detections":
                            wideband_detections,
                        "output_directory":
                            output_directory,
                    }
                )

                return

            stitched_result = (
                self.stitch_segments(
                    segments=
                        captured_segments,
                    output_directory=
                        output_directory,
                    edge_trim_fraction=0.10,
                )
            )

            result = {
                "status":
                    "complete",
                "captured_count":
                    len(
                        captured_segments
                    ),
                "segment_count":
                    len(centres),
                "detection_count":
                    len(
                        wideband_detections
                    ),
                "detections":
                    wideband_detections,
                "output_directory":
                    output_directory,
                "saved_segments":
                    saved_segments,
                "stitched_result":
                    stitched_result,
            }

            self.scan_finished.emit(
                result
            )

        except Exception as error:
            self.scan_error.emit(
                repr(error)
            )

        finally:
            if (
                self.inference_worker
                is not None
            ):
                self.inference_worker.shutdown()
                self.inference_worker = None