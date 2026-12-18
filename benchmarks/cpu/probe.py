"""Version-specific PaddleX 3.8 observation, isolated to one serial trial."""

from collections import deque
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from ocrserver.cpu_trace import GenerationTrace, native_reason


def _paddle_mkl():
    """Use only the MKL runtime shipped with the pinned Linux CPU wheel."""
    import ctypes

    import paddle

    library = Path(paddle.__file__).resolve().parent / "libs/libmklml_intel.so"
    mkl = ctypes.CDLL(str(library))
    mkl.MKL_Get_Max_Threads.argtypes = []
    mkl.MKL_Get_Max_Threads.restype = ctypes.c_int
    mkl.MKL_Set_Num_Threads_Local.argtypes = [ctypes.c_int]
    mkl.MKL_Set_Num_Threads_Local.restype = ctypes.c_int
    return mkl


def _paddle_openmp():
    """Use Paddle's own OpenMP library, not the process-wide symbol table."""
    import ctypes

    import paddle

    lib = Path(paddle.__file__).resolve().parent / "libs/libiomp5.so"
    omp = ctypes.CDLL(str(lib))
    omp.omp_get_max_threads.argtypes = []
    omp.omp_get_max_threads.restype = ctypes.c_int
    omp.omp_set_num_threads.argtypes = [ctypes.c_int]
    omp.omp_set_num_threads.restype = None
    return omp


@contextmanager
def decode_scope(model, mkl, omp, threads, observation):
    """Use a separate budget after prefill, on this generation worker only."""
    if threads is None:
        yield
        return
    first = None
    steps = 0
    with ExitStack() as stack:

        def after_head(*args):
            nonlocal first, steps
            if first is None:
                first = perf_counter()
                stack.callback(omp.omp_set_num_threads, omp.omp_get_max_threads())
                omp.omp_set_num_threads(threads)
                stack.enter_context(native_thread_scope(mkl, threads))
                if omp.omp_get_max_threads() != threads:
                    raise RuntimeError("OpenMP ignored the decoder thread count")
            else:
                steps += 1

        hook = model.lm_head.register_forward_post_hook(after_head)
        stack.callback(hook.remove)
        try:
            yield
        finally:
            if first is not None:
                observation.update(
                    decode_threads=threads,
                    decode_steps=steps,
                    decode_seconds=perf_counter() - first,
                )
        if first is None:
            raise RuntimeError("Missing first step in native generation")


@contextmanager
def native_thread_scope(mkl, count):
    """Set MKL in the current generation worker after PaddleX initializes it."""
    if mkl is None:
        yield None
        return
    before = mkl.MKL_Get_Max_Threads()
    previous = mkl.MKL_Set_Num_Threads_Local(count)
    try:
        effective = mkl.MKL_Get_Max_Threads()
        if effective != count:
            raise RuntimeError("MKL did not apply the requested thread count")
        yield {"before": before, "effective": effective}
    finally:
        # Zero restores inheritance from the process instead of pinning this worker.
        mkl.MKL_Set_Num_Threads_Local(previous)


class Probe:
    """One page or isolated crop per call. Never share between pipelines."""

    def __init__(
        self,
        engine: str,
        limit: int = 4096,
        *,
        native_threads=None,
        decode_threads=None,
        compact_first_pass=False,
    ):
        """Start an empty observation for one engine."""
        self.engine = engine
        self.compact_first_pass = compact_first_pass
        self.sampling = {}
        self.native_threads = native_threads
        self.decode_threads = decode_threads
        if decode_threads is not None and (
            engine != "native"
            or not native_threads
            or not 1 <= decode_threads <= native_threads
        ):
            raise ValueError("Decode threads require a sufficient native CPU budget")
        self.mkl_calls = []
        self.limit = limit
        self._recovery = None
        self.trace = GenerationTrace()
        self.crops = []
        self.grids = {}
        self.stage = "first"
        self.group = 0
        self._queue = deque()

    @contextmanager
    def recovery(self, stage, block):
        """Declare the required crop before SDM attempts extraction or dispatch."""
        key = f"{stage}:0:{self.group + 1}:{block}"
        self.trace.expect(key)
        previous = self._recovery
        self._recovery = (key, block)
        try:
            yield
        finally:
            self._recovery = previous
            self._queue.clear()
            if key not in self.trace.finish():
                self.trace.record(key, "skipped")

    def register(self, batch, limits):
        """Queue immutable source identities before a pixel group is dispatched."""
        self.group += 1
        for (page, block), img, query in zip(
            batch["vlm_block_ids"], batch["images"], batch["queries"], strict=True
        ):
            if self._recovery is not None:
                key, block = self._recovery
            else:
                key = f"{self.stage}:{page}:{self.group}:{block}"
                self.trace.expect(key)
            self._queue.append(key)
            if self.compact_first_pass and key.startswith("first:"):
                from ocrserver.cpu_backend import first_pass_options

                self.sampling[key] = first_pass_options(img, query)
            self.crops.append(
                dict(
                    id=key,
                    page=page,
                    block=block,
                    shape=list(img.shape),
                    sha256=sha256(img.tobytes()).hexdigest(),
                    prompt_sha256=sha256(query.encode()).hexdigest(),
                    requested_pixels=list(limits[:2]),
                    **self.sampling.get(key, {}),
                )
            )

    @contextmanager
    def attach(self, core, *, on_group=None):
        """Instrument one predictor and restore it on every exit path."""
        predictor = core.vl_rec_model
        run = core._paddleocr_vl_run_vl_recognition_batches

        def serial(groups, spotting, kwargs):
            for limits, batch in groups.items():
                start = len(self.crops)
                self.register(batch, limits)
                if on_group is not None:
                    on_group(self.crops[start:])
                run(
                    {limits: batch},
                    spotting,
                    dict(kwargs or {}, max_new_tokens=self.limit),
                )
                if self._queue:
                    raise RuntimeError("Not all crops reached the recognizer")

        with ExitStack() as stack:
            stack.enter_context(
                patch.object(core, "_paddleocr_vl_run_vl_recognition_batches", serial)
            )
            if self.engine == "llama":
                client = predictor.genai_client
                create = client.create_chat_completion

                def completion(*args, **kwargs):
                    key = self._queue.popleft()
                    kwargs.update(self.sampling.pop(key, {}))
                    future = create(*args, **kwargs)
                    self.trace.observe(key, future)
                    return future

                stack.enter_context(
                    patch.object(client, "create_chat_completion", completion)
                )
            else:
                model = predictor.infer
                generate = model.generate
                tokenizer = predictor.processor.tokenizer
                mkl = _paddle_mkl() if self.native_threads is not None else None
                omp = _paddle_openmp() if self.decode_threads is not None else None

                def local(inputs, **kwargs):
                    with native_thread_scope(mkl, self.native_threads) as observation:
                        if observation is not None:
                            self.mkl_calls.append(observation)
                        with decode_scope(
                            model, mkl, omp, self.decode_threads, observation
                        ):
                            result = generate(inputs, **kwargs)
                    for ids, grid in zip(
                        result[0].tolist(),
                        inputs["image_grid_thw"].tolist(),
                        strict=True,
                    ):
                        key = self._queue.popleft()
                        _, h, w = grid
                        self.grids[key] = dict(
                            width=w * 14, height=h * 14, visual_tokens=w * h // 4
                        )
                        self.trace.record(
                            key,
                            native_reason(
                                ids,
                                tokenizer.eos_token_id,
                                tokenizer.pad_token_id,
                                kwargs["max_new_tokens"],
                            ),
                        )
                    return result

                stack.enter_context(patch.object(model, "generate", local))
            yield
