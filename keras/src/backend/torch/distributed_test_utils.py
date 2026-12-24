"""Shared test utilities for PyTorch distributed tests."""

import os
import threading

import torch
from torch.testing._internal.distributed import multi_threaded_pg

from keras.src.backend.torch import distribution_lib


class TorchDistributedTestMixin:
    """Mixin that manages a single torch.distributed process group lifecycle.

    Use this mixin with ``testing.TestCase`` for any test class that needs
    ``torch.distributed`` (e.g. DTensor, DDP, etc.).  It:

    * Initialises the gloo process group **once** in ``setUpClass`` and
      destroys it **once** in ``tearDownClass``, avoiding the gloo
      ``TIME_WAIT`` hang that occurs when re-initialising per test.
    * Saves and restores all environment variables that
      ``distribution_lib.initialize()`` touches (``MASTER_ADDR``,
      ``MASTER_PORT``, ``WORLD_SIZE``, ``RANK``).

    Subclasses can override ``_master_port`` to use a different port
    (default ``"29500"``).
    """

    _master_port = "29500"

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._saved_env = {}
        for key, value in [
            ("MASTER_ADDR", "localhost"),
            ("MASTER_PORT", cls._master_port),
            # distribution_lib.initialize() also sets these via setdefault.
            ("WORLD_SIZE", None),
            ("RANK", None),
        ]:
            cls._saved_env[key] = os.environ.get(key)
            if value is not None:
                os.environ[key] = value

        if not torch.distributed.is_initialized():
            distribution_lib.initialize(num_processes=1, process_id=0)

    @classmethod
    def tearDownClass(cls):
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

        for key, old_value in cls._saved_env.items():
            if old_value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_value

        super().tearDownClass()


def run_on_threaded_processes(fn, num_processes=2):
    """Runs `fn(process_id)` on each process of a threaded process group.

    The processes are threads of the test process that talk through torch's
    threaded process group, so this needs no launcher and no open port.

    Returns:
        The list of the values returned by `fn`, in process order.
    """
    multi_threaded_pg._install_threaded_pg()
    torch._C._distributed_c10d._set_thread_isolation_mode(True)
    store = torch.distributed.HashStore()
    results = [None] * num_processes
    errors = []

    def worker(process_id):
        torch.distributed.init_process_group(
            "threaded",
            rank=process_id,
            world_size=num_processes,
            store=store,
        )
        try:
            results[process_id] = fn(process_id)
        except BaseException as e:
            errors.append(e)
            multi_threaded_pg.ProcessLocalGroup.exception_handle(e)
        finally:
            torch.distributed.destroy_process_group()

    threads = [
        threading.Thread(target=worker, args=(process_id,))
        for process_id in range(num_processes)
    ]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=120)
    finally:
        torch._C._distributed_c10d._set_thread_isolation_mode(False)
        multi_threaded_pg._uninstall_threaded_pg()
    if errors:
        raise errors[0]
    if any(thread.is_alive() for thread in threads):
        raise TimeoutError("A threaded process did not finish.")
    return results
