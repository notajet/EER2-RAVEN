"""Inference Controller for the RAVEN RF System."""

from PyQt5.QtCore import (
    QObject,
    QThread,
    QTimer,
    pyqtSignal,
)

from inference.tensorrt_worker import TensorRTWorker

class InferenceController(QObject):
    """Manages inference timing, reqeusts and the background worker."""

    # Send spectrogram images to the inference worker thread
    request_inference = pyqtSignal(object)

    # Send completed predictions back to the main application
    detections_ready = pyqtSignal(object)

    # Send simple inference-state updates to the GUI
    status_changed = pyqtSignal(str)

    #send inference error messages to the GUI
    error_occurred = pyqtSignal(str)

    def __init__(self, inference_interval_ms = 3000, parent=None):
        """Initialize the inference controller."""
        super().__init__(parent)

        self.latest_model_image = None
        self.latest_frequency_range = None
        self.spectrogram_ready = False
        self.inference_busy = False

        ###============================================
        # Set up the automatic inference timer
        self.inference_timer = QTimer(self)

        self.inference_timer.setInterval(
            inference_interval_ms
        )

        self.inference_timer.timeout.connect(
            self.request_model_inference
        )
        ###============================================

        ###============================================
        # Set up the background Roboflow worker
        self.inference_thread = QThread()
        self.inference_worker = TensorRTWorker()

        self.inference_worker.moveToThread(
            self.inference_thread
        )

        self.request_inference.connect(
            self.inference_worker.run_inference
        )

        self.inference_worker.detections_ready.connect(
            self.handle_detections
        )

        self.inference_worker.inference_started.connect(
            self.handle_inference_started
        )

        self.inference_worker.inference_finished.connect(
            self.handle_inference_finished
        )

        self.inference_worker.inference_error.connect(
            self.handle_inference_error
        )

        self.inference_thread.start()
        ###============================================


    def update_input(
        self,
        model_image,
        start_frequency_mhz,
        stop_frequency_mhz,
        spectrogram_ready,
    ):
        """Store the latest spectrogram image and frequency range."""
        if model_image is None:
            self.latest_model_image = None

        else:
            self.latest_model_image = model_image.copy()

        self.latest_frequency_range = (
            float(start_frequency_mhz),
            float(stop_frequency_mhz),
        )

        self.spectrogram_ready = bool(
            spectrogram_ready
        )


    def start(self):
        """Start automatic inference requests."""
        self.inference_timer.start()

        self.status_changed.emit(
            "waiting"
        )


    def stop(self):
        """Stop inference requests and clear stored input data."""
        self.inference_timer.stop()

        self.latest_model_image = None
        self.latest_frequency_range = None
        self.spectrogram_ready = False
        self.inference_busy = False

        self.status_changed.emit(
            "idle"
        )


    def request_model_inference(self):
        """Send the latest spectrogram image to the inference worker."""
        if self.inference_busy:
            return

        if self.latest_model_image is None:
            return

        if self.latest_frequency_range is None:
            return

        if not self.spectrogram_ready:
            return

        request = {
            "image": self.latest_model_image.copy(),
            "start_frequency_mhz": (
                self.latest_frequency_range[0]
            ),
            "stop_frequency_mhz": (
                self.latest_frequency_range[1]
            ),
        }

        self.inference_busy = True

        self.request_inference.emit(
            request
        )


    def handle_detections(self, result):
        """Forward completed detections to the main application."""
        self.detections_ready.emit(
            result
        )

        self.status_changed.emit(
            "complete"
        )


    def handle_inference_started(self):
        """Update the inference state when processing begins."""
        self.status_changed.emit(
            "analysing"
        )


    def handle_inference_finished(self):
        """Allow the next inference request."""
        self.inference_busy = False


    def handle_inference_error(self, error):
        """Handle an error returned by the inference worker."""
        self.inference_busy = False

        self.status_changed.emit(
            "error"
        )

        self.error_occurred.emit(
            str(error)
        )


    def shutdown(self):
        """Stop the controller and close its worker thread."""
        self.stop()

        self.inference_thread.quit()
        self.inference_thread.wait(3000)