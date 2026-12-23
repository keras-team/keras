"""Tests for PyTorch backend core utilities."""

import concurrent.futures
import threading

import ml_dtypes
import numpy as np
import pytest
import torch
from absl.testing import parameterized
from torch._dynamo.testing import CompileCounter
from torch.distributed.device_mesh import DeviceMesh as TorchDeviceMesh
from torch.distributed.tensor import DTensor
from torch.distributed.tensor import Replicate

from keras.src import backend
from keras.src import layers
from keras.src import ops
from keras.src import testing
from keras.src.backend import config
from keras.src.backend.common import AutocastScope
from keras.src.backend.common import StatelessScope
from keras.src.backend.common import standardize_dtype
from keras.src.backend.common.global_state import clear_session
from keras.src.backend.torch import distribution_lib
from keras.src.backend.torch.distributed_test_utils import (
    TorchDistributedTestMixin,
)
from keras.src.backend.torch.ops import core as torch_core
from keras.src.backend.torch.ops.core import KerasDTensorPromotionMode
from keras.src.backend.torch.ops.core import Variable
from keras.src.backend.torch.ops.core import convert_to_tensor
from keras.src.backend.torch.ops.core import get_device
from keras.src.backend.torch.ops.core import slice as torch_slice
from keras.src.backend.torch.ops.core import to_torch_dtype
from keras.src.backend.torch.test_utils import capture_cuda_graph
from keras.src.backend.torch.test_utils import skip_unless_cuda
from keras.src.distribution.distribution_lib import DataParallel
from keras.src.distribution.distribution_lib import DeviceMesh
from keras.src.distribution.distribution_lib import LayoutMap
from keras.src.distribution.distribution_lib import ModelParallel
from keras.src.distribution.distribution_lib import set_distribution
from keras.src.testing.test_utils import named_product


def _get_backed_symint(hint=2):
    """Create a backed SymInt via torch.export dynamic shapes."""

    class _M(torch.nn.Module):
        def forward(self, x):
            return x + x.shape[0]

    ep = torch.export.export(
        _M(),
        (torch.randn(hint, 3),),
        dynamic_shapes={"x": {0: torch.export.Dim("batch")}},
    )
    for node in ep.graph.nodes:
        if node.op == "placeholder":
            return node.meta["val"].shape[0]
    raise RuntimeError("Could not extract SymInt from exported program")


def _get_backed_symfloat(hint=2):
    """Create a backed SymFloat from a backed SymInt."""
    return torch.sym_float(_get_backed_symint(hint))


@pytest.mark.skipif(
    config.backend() != "torch", reason="Requires torch backend"
)
class TorchCoreTest(testing.TestCase):
    def _assert_sym_convert(
        self,
        value,
        expected_dtype,
        expected_item=None,
        expected_shape=None,
        expected_values=None,
        dtype=None,
    ):
        result = convert_to_tensor(value, dtype=dtype)
        self.assertIsInstance(result, torch.Tensor)
        self.assertEqual(result.dtype, expected_dtype)
        if expected_item is not None:
            self.assertEqual(result.item(), expected_item)
        if expected_shape is not None:
            self.assertEqual(tuple(result.shape), expected_shape)
        if expected_values is not None:
            self.assertListEqual(result.tolist(), expected_values)

    def test_convert_to_tensor_symint_scalar(self):
        self._assert_sym_convert(
            _get_backed_symint(5), torch.int64, expected_item=5
        )

    def test_convert_to_tensor_symfloat_scalar(self):
        self._assert_sym_convert(
            _get_backed_symfloat(5), torch.float32, expected_item=5.0
        )

    def test_convert_to_tensor_list_of_symint(self):
        self._assert_sym_convert(
            [_get_backed_symint(3), _get_backed_symint(4)],
            torch.int64,
            expected_shape=(2,),
            expected_values=[3, 4],
        )

    def test_convert_to_tensor_tuple_of_symfloat(self):
        self._assert_sym_convert(
            (_get_backed_symfloat(3), _get_backed_symfloat(4)),
            torch.float32,
            expected_shape=(2,),
            expected_values=[3.0, 4.0],
        )

    def test_convert_to_tensor_nested_list_of_symint(self):
        self._assert_sym_convert(
            [[_get_backed_symint(3), _get_backed_symint(4)]],
            torch.int64,
            expected_shape=(1, 2),
            expected_values=[[3, 4]],
        )

    def test_convert_to_tensor_explicit_dtype_for_symint(self):
        self._assert_sym_convert(
            _get_backed_symint(5),
            torch.float32,
            dtype="float32",
        )

    @parameterized.named_parameters(
        ("convert_to_tensor", lambda x: convert_to_tensor(1.5)),
        ("convert_to_tensor_int8", lambda x: convert_to_tensor(3, "int8")),
        ("convert_to_tensor_bool", lambda x: convert_to_tensor(True)),
        ("cast", lambda x: ops.cast(2.0, "bfloat16")),
        ("full", lambda x: ops.full((2, 3), 1.5)),
        ("full_like", lambda x: ops.full_like(x, 7)),
        ("add", lambda x: ops.add(x, 1.0)),
        ("clip", lambda x: ops.clip(x, -1, 1)),
    )
    def test_python_number_ops_capture_in_cuda_graph(self, fn):
        # A Python number is filled on the device. A copy from the host
        # would make the capture fail.
        skip_unless_cuda(self)
        x = convert_to_tensor(np.arange(6, dtype="float32").reshape(2, 3))
        eager, replayed = capture_cuda_graph(lambda: fn(x))
        self.assertAllEqual(replayed, eager)

    @parameterized.named_parameters(
        named_product(
            value=(0, -1, 127, 255, 2**31, 1e-7, -0.0, 1.7, 448.0, 7e4)
            + (1e39, -1e39, float("inf"), float("nan"), True, False),
            dtype=("float32", "bfloat16", "float16", "int8", "uint8")
            + ("int32", "int64", "bool"),
        )
    )
    def test_python_number_converts_as_torch_as_tensor_does(self, value, dtype):
        # The fill on the device gives the values of `torch.as_tensor`,
        # which also saturates a float out of the range of the dtype.
        def as_bytes(t):
            t = t.cpu().reshape(-1)
            return t if t.dtype == torch.bool else t.view(torch.uint8)

        torch_dtype = to_torch_dtype(dtype)
        try:
            expected = torch.as_tensor(value, dtype=torch_dtype)
        except (RuntimeError, OverflowError) as e:
            with self.assertRaises(type(e)):
                convert_to_tensor(value, dtype)
            return
        result = convert_to_tensor(value, dtype)
        self.assertEqual(result.dtype, torch_dtype)
        self.assertTrue(torch.equal(as_bytes(result), as_bytes(expected)))
        filled = ops.full((2,), value, dtype)
        self.assertTrue(
            torch.equal(as_bytes(filled), as_bytes(expected).repeat(2))
        )

    def _bfloat16_array(self):
        x = np.arange(-6, 6, dtype="float32").reshape(3, 4) / 4
        return x.astype(ml_dtypes.bfloat16)

    def test_convert_to_tensor_bfloat16_ndarray(self):
        x = self._bfloat16_array()
        result = convert_to_tensor(x)
        self.assertEqual(result.dtype, torch.bfloat16)
        self.assertEqual(tuple(result.shape), x.shape)
        self.assertAllClose(result.to(torch.float32), x.astype("float32"))
        # Explicitly requesting bfloat16 gives the same result.
        result = convert_to_tensor(x, dtype="bfloat16")
        self.assertEqual(result.dtype, torch.bfloat16)
        self.assertAllClose(result.to(torch.float32), x.astype("float32"))
        # Scalar and empty arrays.
        result = convert_to_tensor(np.array(1.5, dtype=ml_dtypes.bfloat16))
        self.assertEqual(result.dtype, torch.bfloat16)
        self.assertEqual(tuple(result.shape), ())
        self.assertEqual(result.item(), 1.5)
        result = convert_to_tensor(np.zeros((0, 3), dtype=ml_dtypes.bfloat16))
        self.assertEqual(result.dtype, torch.bfloat16)
        self.assertEqual(tuple(result.shape), (0, 3))

    @pytest.mark.skipif(
        "cpu" not in get_device(),
        reason="Memory can only be shared with NumPy on CPU.",
    )
    def test_convert_to_tensor_bfloat16_ndarray_shares_memory(self):
        x = self._bfloat16_array()
        result = convert_to_tensor(x)
        self.assertEqual(result.data_ptr(), x.ctypes.data)
        x[0, 0] = 100.0
        self.assertEqual(result[0, 0].item(), 100.0)

    @parameterized.named_parameters(
        ("negative_strides", lambda x: x[::-1, ::-1], False),
        ("non_contiguous", lambda x: x[:, ::2], True),
        ("transposed", lambda x: x.T, True),
        ("fortran_order", np.asfortranarray, True),
    )
    def test_convert_to_tensor_bfloat16_ndarray_layouts(self, fn, shares):
        x = fn(self._bfloat16_array())
        result = convert_to_tensor(x)
        self.assertEqual(result.dtype, torch.bfloat16)
        self.assertEqual(tuple(result.shape), x.shape)
        self.assertAllClose(result.to(torch.float32), x.astype("float32"))
        if "cpu" in get_device():
            shared = np.shares_memory(x, result.view(torch.uint16).numpy())
            self.assertEqual(shared, shares)

    def test_convert_to_tensor_bfloat16_ndarray_non_writable(self):
        x = self._bfloat16_array()
        x.flags.writeable = False
        result = convert_to_tensor(x)
        self.assertEqual(result.dtype, torch.bfloat16)
        self.assertAllClose(result.to(torch.float32), x.astype("float32"))
        # A non-writable array is copied, the tensor can be written to.
        result[0, 0] = 100.0
        self.assertEqual(x[0, 0], -1.5)

    def test_convert_to_tensor_bfloat16_ndarray_from_bytes(self):
        # ml_dtypes has no byte-swapped bfloat16, a big-endian buffer has to
        # be decoded through uint16 and comes out in native byte order.
        x = self._bfloat16_array()
        big_endian = x.view(np.uint16).astype(">u2").tobytes()
        decoded = np.frombuffer(big_endian, dtype=">u2").astype(np.uint16)
        result = convert_to_tensor(decoded.view(ml_dtypes.bfloat16))
        self.assertEqual(result.dtype, torch.bfloat16)
        self.assertAllClose(
            result.to(torch.float32), x.astype("float32").reshape(-1)
        )

    @parameterized.named_parameters(
        named_product(dtype=["float16", "float32", "float64", "int32"])
    )
    def test_convert_to_tensor_bfloat16_ndarray_explicit_dtype(self, dtype):
        x = self._bfloat16_array()
        result = convert_to_tensor(x, dtype=dtype)
        self.assertEqual(result.dtype, to_torch_dtype(dtype))
        self.assertAllClose(result, x.astype(dtype))
        # The source array is not modified by the cast.
        self.assertAllClose(
            x.astype("float32"), self._bfloat16_array().astype("float32")
        )

    @parameterized.named_parameters(
        named_product(
            dtype=["bool", "uint8", "int32", "int64", "float16", "float32"]
            + ["float64"]
        )
    )
    def test_convert_to_tensor_ndarray_does_not_share_memory(self, dtype):
        # Only bfloat16 arrays are converted without a copy.
        x = np.ones((2, 3), dtype=dtype)
        result = convert_to_tensor(x)
        self.assertEqual(standardize_dtype(result.dtype), dtype)
        self.assertAllClose(result, x)
        result = result.cpu()
        result[0, 0] = 0
        self.assertEqual(x[0, 0], 1)

    def test_convert_to_tensor_uint32_ndarray(self):
        x = np.array([0, 1, 2**32 - 1], dtype="uint32")
        result = convert_to_tensor(x)
        self.assertEqual(result.dtype, torch.int64)
        self.assertListEqual(result.tolist(), [0, 1, 2**32 - 1])

    def test_variable_does_not_share_memory_with_bfloat16_ndarray(self):
        x = self._bfloat16_array()
        expected = x.astype("float32")
        v = Variable(x)
        self.assertEqual(v.dtype, "bfloat16")
        v.assign_add(np.ones(x.shape, dtype="float32"))
        self.assertAllClose(x.astype("float32"), expected)
        self.assertAllClose(v.value.to(torch.float32), expected + 1)
        # Assigning converts without a copy and then copies into the variable.
        y = self._bfloat16_array()
        v.assign(y)
        v.assign_add(np.ones(x.shape, dtype="float32"))
        self.assertAllClose(y.astype("float32"), expected)
        self.assertAllClose(v.value.to(torch.float32), expected + 1)

    def _get_other_device(self):
        """Returns a device type that is not the type of `get_device()`."""
        keras_device = get_device().split(":")[0]
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
        if torch.backends.mps.is_available():
            devices.append("mps")
        for device in devices:
            if device != keras_device:
                return device
        self.skipTest(
            f"Needs a device other than `get_device()` ({keras_device!r}). "
            "This host has no CUDA or MPS device."
        )

    def _get_inputs_gradient(self, fn, x_value, device):
        x = torch.tensor(x_value, device=device, requires_grad=True)
        fn(x).sum().backward()
        return x.grad

    def test_custom_gradient_on_inputs_device(self):
        """The gradient is on the device of the input, not `get_device()`."""
        other_device = self._get_other_device()

        @ops.custom_gradient
        def scaled_square(x):
            def grad_fn(*args, upstream=None):
                if upstream is None:
                    (upstream,) = args
                return ops.multiply(upstream, ops.multiply(3.0, x))

            return ops.square(x), grad_fn

        x_value = np.arange(6, dtype="float32").reshape(2, 3)
        grad = self._get_inputs_gradient(scaled_square, x_value, other_device)
        expected = self._get_inputs_gradient(
            scaled_square, x_value, get_device()
        )
        self.assertEqual(grad.device.type, other_device)
        # The custom gradient is 3 * x, not the autodiff gradient 2 * x.
        self.assertAllClose(grad, 3.0 * x_value)
        self.assertAllClose(grad, expected)

    @parameterized.named_parameters(("int8", "int8"), ("int4", "int4"))
    def test_quantized_dense_inputs_gradient_on_inputs_device(self, mode):
        """The quantized forward uses a custom gradient for the inputs."""
        other_device = self._get_other_device()
        layer = layers.Dense(8)
        layer.build((None, 16))
        layer.quantize(mode)

        x_value = np.random.RandomState(0).standard_normal((2, 16))
        x_value = x_value.astype("float32")
        grad = self._get_inputs_gradient(layer, x_value, other_device)
        expected = self._get_inputs_gradient(layer, x_value, get_device())
        self.assertEqual(grad.device.type, other_device)
        self.assertAllClose(grad, expected)

    def test_slice_fast_path_accepts_symint(self):
        """slice fast path should accept SymInt without crashing."""
        x = torch.arange(24).reshape(2, 3, 4)
        batch = _get_backed_symint(2)
        start_indices = [0, 0, 0]
        shape = [batch, 2, 2]
        result = torch_slice(x, start_indices, shape)
        self.assertEqual(tuple(result.shape), (2, 2, 2))

    def test_slice_with_zero_d_tensor_start_indices(self):
        """slice must accept 0-d integer tensors as start indices."""
        device = get_device()
        x = torch.arange(10, dtype=torch.float32).reshape(2, 5).to(device)
        out = torch_slice(
            x,
            [torch.tensor(0).to(device), torch.tensor(1).to(device)],
            [2, 3],
        )
        expected = x[0:2, 1:4]
        self.assertAllClose(out, expected)

    def test_to_static_index_rejects_tensor(self):
        """Tensor bounds must be rejected so `slice()` keeps them traceable."""
        from keras.src.backend.torch.ops.core import _to_static_index

        with self.assertRaises(TypeError):
            _to_static_index(torch.tensor(0))
        with self.assertRaises(TypeError):
            _to_static_index(torch.tensor(0.0))

    def test_slice_export_preserves_dynamic_dim(self):
        """A numpy-int bound alongside a symbolic dim keeps the dim dynamic."""

        class _SliceModule(torch.nn.Module):
            def forward(self, x):
                n = x.shape[0]
                return torch_slice(x, [np.int64(0), 0], [n, 2])

        ep = torch.export.export(
            _SliceModule(),
            (torch.arange(8).reshape(2, 4),),
            dynamic_shapes={"x": {0: torch.export.Dim("batch", min=2)}},
        )
        # Re-running with a different batch size must work; a specialized dim
        # would have failed export above or fixed the first output dim to 2.
        out = ep.module()(torch.arange(12).reshape(3, 4))
        self.assertEqual(tuple(out.shape), (3, 2))

    @parameterized.parameters(((3,),), ((2, 3),))
    def test_custom_gradient_single_output(self, shape):
        """A result with no `grad_fn` is the output and has no gradient."""
        calls = 0

        @torch_core.custom_gradient
        def triple(x):
            nonlocal calls
            calls += 1
            return x * 3.0

        x = torch.ones(shape, requires_grad=True)
        y = triple(x)
        self.assertEqual(calls, 1)
        self.assertEqual(tuple(y.shape), shape)
        self.assertAllClose(y, np.full(shape, 3.0))
        with self.assertRaisesRegex(ValueError, "grad_fn must be provided"):
            y.sum().backward()

    @parameterized.named_parameters(
        ("float16", "float16"),
        ("bfloat16", "bfloat16"),
    )
    def test_variable_meta_device_respects_autocast(self, ac_dtype):
        expected_dtype = to_torch_dtype(ac_dtype)
        v_autocast = Variable(
            np.ones((4, 4), dtype="float32"), dtype="float32", autocast=True
        )
        v_no_autocast = Variable(
            np.ones((4, 4), dtype="float32"), dtype="float32", autocast=False
        )
        v_int = Variable(
            np.ones((4, 4), dtype="int32"), dtype="int32", trainable=False
        )

        with AutocastScope(ac_dtype), backend.device_scope("meta"):
            val = v_autocast.value
            self.assertEqual(val.device.type, "meta")
            self.assertEqual(val.dtype, expected_dtype)
            self.assertEqual(tuple(val.shape), (4, 4))

            val_no_ac = v_no_autocast.value
            self.assertEqual(val_no_ac.device.type, "meta")
            self.assertEqual(val_no_ac.dtype, torch.float32)

            val_int = v_int.value
            self.assertEqual(val_int.device.type, "meta")
            self.assertEqual(val_int.dtype, torch.int32)

        override = torch.ones((4, 4), dtype=torch.float32)
        with (
            StatelessScope(state_mapping=[(v_autocast, override)]),
            AutocastScope(ac_dtype),
            backend.device_scope("meta"),
        ):
            val_stateless = v_autocast.value
            self.assertEqual(val_stateless.device.type, "meta")
            self.assertEqual(val_stateless.dtype, expected_dtype)

        with StatelessScope():
            v_deferred = Variable(
                initializer=lambda shape, dtype: torch.ones(
                    shape, dtype=to_torch_dtype(dtype), device="cpu"
                ),
                shape=(4, 4),
                dtype="float32",
            )
            self.assertIsNone(v_deferred._value)
            with AutocastScope(ac_dtype), backend.device_scope("meta"):
                val_deferred = v_deferred.value
                self.assertEqual(val_deferred.device.type, "meta")
                self.assertEqual(val_deferred.dtype, expected_dtype)


@pytest.mark.skipif(
    config.backend() != "torch", reason="Requires torch backend"
)
@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS device not available"
)
class TorchCoreMpsTest(testing.TestCase):
    def test_convert_to_tensor_downcasts_ndarray_on_mps(self):
        x = np.ones(3, dtype=np.float64)
        with backend.device_scope("mps"):
            out = convert_to_tensor(x)
        self.assertEqual(standardize_dtype(out.dtype), "float32")

        x = np.ones(3, dtype=np.complex128)
        with backend.device_scope("mps"):
            out = convert_to_tensor(x)
        self.assertEqual(standardize_dtype(out.dtype), "complex64")

    def test_convert_to_tensor_downcasts_sequence_on_mps(self):
        x = [np.float64(1.0), np.float64(2.0)]
        with backend.device_scope("mps"):
            out = convert_to_tensor(x)
        self.assertEqual(standardize_dtype(out.dtype), "float32")

    def test_convert_to_tensor_downcasts_torch_tensor_on_mps(self):
        x = torch.ones(3, dtype=torch.float64)
        with backend.device_scope("mps"):
            out = convert_to_tensor(x)
        self.assertEqual(standardize_dtype(out.dtype), "float32")

    def test_convert_to_tensor_meta_tensor_on_mps(self):
        x = torch.empty(3, dtype=torch.float64, device="meta")
        with backend.device_scope("mps"):
            out = convert_to_tensor(x)
            self.assertEqual(standardize_dtype(out.dtype), "float32")
            out = convert_to_tensor(x, dtype="float32")
            self.assertEqual(standardize_dtype(out.dtype), "float32")

    def test_convert_to_tensor_explicit_float64_raises_on_mps(self):
        x = np.ones(3, dtype=np.float64)
        with backend.device_scope("mps"):
            with self.assertRaises((RuntimeError, TypeError)):
                convert_to_tensor(x, dtype="float64")

    def test_convert_to_tensor_explicit_float32_no_downcast(self):
        x = np.ones(3, dtype=np.float64)
        with backend.device_scope("mps"):
            out = convert_to_tensor(x, dtype="float32")
        self.assertEqual(standardize_dtype(out.dtype), "float32")

    def test_convert_to_tensor_no_downcast_on_cpu(self):
        x = np.ones(3, dtype=np.float64)
        with backend.device_scope("cpu"):
            out = convert_to_tensor(x)
        self.assertEqual(standardize_dtype(out.dtype), "float64")


@pytest.mark.skipif(
    config.backend() != "torch", reason="Requires torch backend"
)
@pytest.mark.no_pytest_xdist
class TorchCoreDistributedTest(TorchDistributedTestMixin, testing.TestCase):
    def tearDown(self):
        super().tearDown()

        # Reset Keras-level distribution state after each test.
        set_distribution(None)
        torch_core.deactivate_dtensor_promotion()

    def test_keras_dtensor_promotion_mode(self):
        device_type = torch_core.get_device().split(":")[0]
        mesh = TorchDeviceMesh(device_type, np.array([0]))
        local_tensor = torch.ones((2, 2), device=device_type)
        dtensor = DTensor.from_local(
            local_tensor, device_mesh=mesh, placements=[Replicate()]
        )

        plain_tensor = torch.zeros((2, 2), device=device_type)

        with KerasDTensorPromotionMode():
            # Test simple addition
            result = dtensor + plain_tensor
            self.assertIsInstance(result, DTensor)
            self.assertTrue(
                torch.allclose(
                    result.to_local(),
                    torch.ones((2, 2), device=device_type),
                )
            )

            # Test in-place
            dtensor += plain_tensor
            self.assertIsInstance(dtensor, DTensor)

            # Test nested structures
            result = torch.addcmul(dtensor, plain_tensor, dtensor, value=0.5)
            self.assertIsInstance(result, DTensor)

    def test_activate_and_deactivate_dtensor_promotion(self):
        device_type = torch_core.get_device().split(":")[0]
        mesh = TorchDeviceMesh(device_type, np.array([0]))
        local_tensor = torch.ones((2, 2), device=device_type)
        dtensor = DTensor.from_local(
            local_tensor, device_mesh=mesh, placements=[Replicate()]
        )

        torch_core.activate_dtensor_promotion()

        plain_tensor = torch.zeros((2, 2), device=device_type)
        result = dtensor + plain_tensor
        self.assertIsInstance(result, DTensor)
        self.assertTrue(
            torch.allclose(
                result.to_local(), torch.ones((2, 2), device=device_type)
            )
        )

        torch_core.deactivate_dtensor_promotion()

        with self.assertRaisesRegex(
            RuntimeError, "mixed torch.Tensor and DTensor"
        ):
            dtensor + plain_tensor

    def _sharded_distribution(self):
        mesh = DeviceMesh(
            shape=(1,),
            axis_names=["model"],
            devices=np.array([distribution_lib.list_devices()[0]]),
        )
        layout_map = LayoutMap(mesh)
        layout_map[".*"] = (None, "model")
        return ModelParallel(layout_map=layout_map)

    def test_dtensor_promotion_is_per_thread(self):
        dist = self._sharded_distribution()
        ones = np.ones((2, 2), dtype="float32")

        def worker(v):
            # The distribution is per thread, so the worker enters its own
            # scope while the main thread is still in its scope.
            with dist.scope():
                v.assign_add(ones)

        with dist.scope():
            v = Variable(np.zeros((2, 2), dtype="float32"))
            self.assertIsInstance(v.value.data, DTensor)
            with concurrent.futures.ThreadPoolExecutor(1) as executor:
                # `result()` re-raises any error from the worker thread.
                executor.submit(worker, v).result()
            # The worker's scope exit leaves this thread's promotion active.
            v.assign_add(ones)
        self.assertAllClose(v, 2 * ones)

        # Leaving the scope ends the promotion on this thread.
        with self.assertRaisesRegex(
            RuntimeError, "mixed torch.Tensor and DTensor"
        ):
            v.assign_add(ones)

    def test_clear_session_ends_dtensor_promotion(self):
        dist = self._sharded_distribution()
        ones = np.ones((2, 2), dtype="float32")

        with dist.scope():
            v = Variable(np.zeros((2, 2), dtype="float32"))
            v.assign_add(ones)
            # `clear_session()` resets the distribution, so the promotion
            # ends with it and does not stay after the scope.
            clear_session()
            with self.assertRaisesRegex(
                RuntimeError, "mixed torch.Tensor and DTensor"
            ):
                v.assign_add(ones)
        with self.assertRaisesRegex(
            RuntimeError, "mixed torch.Tensor and DTensor"
        ):
            v.assign_add(ones)
        self.assertAllClose(v, ones)

    def test_clear_session_on_other_thread_ends_dtensor_promotion(self):
        dist = self._sharded_distribution()
        ones = np.ones((2, 2), dtype="float32")
        with dist.scope():
            v = Variable(np.zeros((2, 2), dtype="float32"))
        entered = threading.Event()
        cleared = threading.Event()

        def worker():
            with dist.scope():
                entered.set()
                cleared.wait(timeout=60)
            # `clear_session()` on the main thread does not leave the
            # worker's mode on the worker's dispatch stack.
            with self.assertRaisesRegex(
                RuntimeError, "mixed torch.Tensor and DTensor"
            ):
                v.assign_add(ones)

        with concurrent.futures.ThreadPoolExecutor(1) as executor:
            future = executor.submit(worker)
            entered.wait(timeout=60)
            clear_session()
            cleared.set()
            future.result()

    def test_convert_to_numpy_dtensor(self):
        device_type = torch_core.get_device().split(":")[0]
        mesh = TorchDeviceMesh(device_type, np.array([0]))
        dtensor = DTensor.from_local(
            torch.ones((2, 2), device=device_type),
            device_mesh=mesh,
            placements=[Replicate()],
        )

        nv = torch_core.convert_to_numpy(dtensor)
        self.assertIsInstance(nv, np.ndarray)
        self.assertEqual(nv.shape, (2, 2))
        self.assertTrue(np.allclose(nv, 1.0))

    def test_dtensor_variable_repr_leaves_out_value(self):
        mesh = DeviceMesh(
            shape=(1,),
            axis_names=["x"],
            devices=np.array([distribution_lib.list_devices()[0]]),
        )

        layout_map = LayoutMap(mesh)
        layout_map[".*"] = ("x", None)
        dist = ModelParallel(layout_map=layout_map)

        set_distribution(dist)

        v = Variable(torch.ones((2, 2)))

        self.assertIsInstance(v.value.data, DTensor)
        self.assertNotIn("value=", repr(v))
        self.assertIn("shape=(2, 2)", repr(v))

    @parameterized.parameters(
        ("callable",),
        ("parameter",),
        ("tensor_with_grad",),
    )
    def test_variable_initialize_distributed(self, init_type):
        mesh = DeviceMesh(
            shape=(1,),
            axis_names=["x"],
            devices=np.array([distribution_lib.list_devices()[0]]),
        )

        layout_map = LayoutMap(mesh)
        layout_map[".*"] = ("x", None)
        dist = ModelParallel(layout_map=layout_map)

        set_distribution(dist)

        if init_type == "callable":

            def initializer(shape, dtype):
                return torch.ones(shape)

            v = Variable(initializer, shape=(2, 2), dtype="float32")
        elif init_type == "parameter":
            v = Variable(torch.nn.Parameter(torch.ones((2, 2))))
        elif init_type == "tensor_with_grad":
            v = Variable(torch.ones((2, 2), requires_grad=True))

        self.assertIsInstance(v.value, torch.nn.Parameter)
        self.assertIsInstance(v.value.data, DTensor)
        self.assertEqual(v.value.device.type, mesh.backend_mesh.device_type)

    def test_variable_direct_assign(self):
        mesh = DeviceMesh(
            shape=(1,),
            axis_names=["x"],
            devices=np.array([distribution_lib.list_devices()[0]]),
        )

        layout_map = LayoutMap(mesh)
        layout_map[".*"] = ("x", None)
        dist = ModelParallel(layout_map=layout_map)

        set_distribution(dist)

        v = Variable(torch.ones((2, 2)))

        self.assertIsInstance(v.value, torch.nn.Parameter)
        self.assertIsInstance(v.value.data, DTensor)

        new_val = torch.zeros((2, 2))
        v._direct_assign(new_val)

        self.assertIsInstance(v.value.data, DTensor)
        self.assertTrue(
            torch.allclose(
                v.value.data.to_local(),
                torch.zeros((2, 2), device=v.value.data.to_local().device),
            )
        )

    def test_data_parallel_scope_keeps_torch_compile(self):
        mesh = DeviceMesh(
            shape=(1,),
            axis_names=["batch"],
            devices=np.array([distribution_lib.list_devices()[0]]),
        )
        counter = CompileCounter()

        def add_one(x):
            return x + 1

        torch._dynamo.reset()
        with DataParallel(device_mesh=mesh).scope():
            result = torch.compile(add_one, backend=counter)(torch.zeros(2))

        # TorchDynamo skips every frame while a dispatch mode is active.
        self.assertEqual(counter.frame_count, 1)
        self.assertAllClose(result, np.ones(2))
