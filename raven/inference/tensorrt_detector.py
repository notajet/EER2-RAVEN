"""Local TensorRT inference backend for RAVEN."""

from __future__ import print_function

import os

import numpy as np
import pycuda.autoinit
import pycuda.driver as cuda
import tensorrt as trt


TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


class TensorRTDetector(object):
    """Load and run a TensorRT inference engine."""

    def __init__(self, engine_path):
        """Initialise the TensorRT engine and allocate buffers."""

        if not os.path.isfile(engine_path):
            raise IOError(
                "TensorRT engine was not found: {}".format(engine_path)
            )

        self.engine_path = engine_path
        self.runtime = trt.Runtime(TRT_LOGGER)

        with open(engine_path, "rb") as engine_file:
            engine_data = engine_file.read()

        self.engine = self.runtime.deserialize_cuda_engine(engine_data)

        if self.engine is None:
            raise RuntimeError(
                "TensorRT could not deserialize the engine."
            )

        self.context = self.engine.create_execution_context()

        if self.context is None:
            raise RuntimeError(
                "TensorRT could not create an execution context."
            )

        self.stream = cuda.Stream()

        self.bindings = []
        self.inputs = []
        self.outputs = []

        self._allocate_buffers()

    def _allocate_buffers(self):
        """Allocate CPU and GPU memory for each engine binding."""

        for binding_index in range(self.engine.num_bindings):
            binding_name = self.engine.get_binding_name(binding_index)

            binding_shape = tuple(
                self.engine.get_binding_shape(binding_index)
            )

            binding_dtype = trt.nptype(
                self.engine.get_binding_dtype(binding_index)
            )

            if any(dimension < 0 for dimension in binding_shape):
                raise RuntimeError(
                    "Dynamic TensorRT bindings are not currently supported: "
                    "{} {}".format(
                        binding_name,
                        binding_shape,
                    )
                )

            element_count = int(trt.volume(binding_shape))

            host_memory = cuda.pagelocked_empty(
                element_count,
                binding_dtype,
            )

            device_memory = cuda.mem_alloc(
                host_memory.nbytes
            )

            self.bindings.append(
                int(device_memory)
            )

            binding_data = {
                "name": binding_name,
                "index": binding_index,
                "shape": binding_shape,
                "dtype": binding_dtype,
                "host": host_memory,
                "device": device_memory,
            }

            if self.engine.binding_is_input(binding_index):
                self.inputs.append(binding_data)
            else:
                self.outputs.append(binding_data)

        if len(self.inputs) != 1:
            raise RuntimeError(
                "Expected one model input, but found {}.".format(
                    len(self.inputs)
                )
            )

    def get_input_shape(self):
        """Return the model input shape."""

        return self.inputs[0]["shape"]

    def get_output_shapes(self):
        """Return all TensorRT output names and shapes."""

        return [
            (
                output["name"],
                output["shape"],
            )
            for output in self.outputs
        ]

    def infer_raw(self, input_tensor):
        """Run inference and return raw output arrays."""

        input_array = np.ascontiguousarray(
            input_tensor,
            dtype=self.inputs[0]["dtype"],
        )

        expected_size = self.inputs[0]["host"].size

        if input_array.size != expected_size:
            raise ValueError(
                "Input has {} values, but the engine expects {} values "
                "with shape {}.".format(
                    input_array.size,
                    expected_size,
                    self.inputs[0]["shape"],
                )
            )

        np.copyto(
            self.inputs[0]["host"],
            input_array.reshape(-1),
        )

        cuda.memcpy_htod_async(
            self.inputs[0]["device"],
            self.inputs[0]["host"],
            self.stream,
        )

        execution_successful = self.context.execute_async_v2(
            bindings=self.bindings,
            stream_handle=self.stream.handle,
        )

        if not execution_successful:
            raise RuntimeError(
                "TensorRT inference execution failed."
            )

        for output in self.outputs:
            cuda.memcpy_dtoh_async(
                output["host"],
                output["device"],
                self.stream,
            )

        self.stream.synchronize()

        output_arrays = []

        for output in self.outputs:
            output_array = np.array(
                output["host"],
                copy=True,
            ).reshape(
                output["shape"]
            )

            output_arrays.append(output_array)

        return output_arrays