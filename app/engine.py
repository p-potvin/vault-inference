"""Inference engine.

Design constraint: 12 GB of VRAM holds exactly one 7B model. So this keeps a
single model resident and evicts it when a request asks for a different one.
A global lock serializes generation — concurrency here would OOM, not speed
things up. That is a hardware fact, not a simplification.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import queue
import threading
from collections.abc import Iterator
from dataclasses import dataclass

import torch
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

from .config import settings
from .registry import ModelSpec, resolve

log = logging.getLogger(__name__)


def _quant_config(spec: ModelSpec) -> BitsAndBytesConfig | None:
    if spec.quant == "4bit":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            # compute cap 8.6 supports bf16 natively; fp16 would lose range for no gain.
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    if spec.quant == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    return None


class _Cancelled(StoppingCriteria):
    """Stops generation when the consumer abandons the stream."""

    def __init__(self, event: threading.Event) -> None:
        self.event = event

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        return self.event.is_set()


def _sampling(temperature: float, top_p: float) -> dict:
    """Sampling kwargs.

    At temperature 0 the sampling knobs must be explicitly cleared, not just left
    unset — models ship non-null `top_k`/`top_p` in their generation_config, and
    transformers warns (and the intent is muddy) if they survive into greedy mode.
    """
    if temperature <= 0:
        return {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
    return {"do_sample": True, "temperature": temperature, "top_p": top_p}


@dataclass
class Resident:
    spec: ModelSpec
    model: object
    tokenizer: object


class Engine:
    def __init__(self) -> None:
        self._resident: Resident | None = None
        self._lock = threading.Lock()

    # -- lifecycle ---------------------------------------------------------

    def _evict(self) -> None:
        if self._resident is None:
            return
        log.info("evicting %s", self._resident.spec.alias)
        self._resident = None
        gc.collect()
        torch.cuda.empty_cache()

    def _load(self, spec: ModelSpec) -> Resident:
        log.info("loading %s (%s, ~%.1f GB)", spec.alias, spec.quant, spec.est_vram_gb)
        kwargs: dict = {
            "cache_dir": str(settings.model_cache_dir),
            "token": settings.hf_token or None,
        }
        tokenizer = AutoTokenizer.from_pretrained(spec.hf_id, **kwargs)

        qc = _quant_config(spec)
        model_kwargs = {
            **kwargs,
            "device_map": "cuda:0",
            # transformers 4.49 consumes `torch_dtype`; the `dtype` alias only
            # exists from 4.56 on. Passing `dtype` here is silently ignored.
            "torch_dtype": torch.bfloat16,
            # sdpa ships inside torch — no flash-attn wheel needed, which matters
            # because flash-attn has no reliable Windows build.
            "attn_implementation": "sdpa",
        }
        if qc is not None:
            model_kwargs["quantization_config"] = qc

        cls = AutoModelForCausalLM if spec.kind == "causal" else AutoModel
        model = cls.from_pretrained(spec.hf_id, **model_kwargs)
        model.eval()
        return Resident(spec=spec, model=model, tokenizer=tokenizer)

    def ensure(self, name: str) -> Resident:
        """Return the named model resident, swapping it in if needed. Caller holds lock."""
        spec = resolve(name)
        if self._resident is not None and self._resident.spec.hf_id == spec.hf_id:
            return self._resident
        self._evict()
        self._resident = self._load(spec)
        return self._resident

    # -- generation --------------------------------------------------------

    def generate(
        self,
        model: str,
        messages: list[dict],
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> tuple[str, int, int]:
        """Blocking generation. Returns (text, prompt_tokens, completion_tokens)."""
        with self._lock:
            res = self.ensure(model)
            inputs = self._encode(res, messages)
            prompt_tokens = int(inputs["input_ids"].shape[-1])

            with torch.inference_mode():
                out = res.model.generate(
                    **inputs,
                    **_sampling(temperature, top_p),
                    max_new_tokens=max_tokens,
                    pad_token_id=res.tokenizer.pad_token_id or res.tokenizer.eos_token_id,
                )
            new = out[0][prompt_tokens:]
            text = res.tokenizer.decode(new, skip_special_tokens=True)
            return text, prompt_tokens, int(new.shape[-1])

    def stream(
        self,
        model: str,
        messages: list[dict],
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> Iterator[str]:
        """Yields text deltas.

        The lock is owned by a worker thread, NOT by this generator. That is
        deliberate: a generator that holds a lock across `yield` leaks it forever
        if the consumer abandons it mid-stream (client disconnect, `head -n`,
        Ctrl-C). One such disconnect used to wedge every later request on this
        server permanently. Tying the lock's lifetime to a thread that always
        runs to completion makes release unconditional.

        Abandoning the returned iterator sets `cancel`, which stops generation
        at the next token instead of burning GPU to max_tokens.
        """
        q: queue.Queue[object] = queue.Queue()
        cancel = threading.Event()
        done = object()

        def worker() -> None:
            try:
                with self._lock:
                    res = self.ensure(model)
                    inputs = self._encode(res, messages)
                    streamer = TextIteratorStreamer(
                        res.tokenizer, skip_prompt=True, skip_special_tokens=True
                    )
                    kwargs = dict(
                        **inputs,
                        **_sampling(temperature, top_p),
                        max_new_tokens=max_tokens,
                        pad_token_id=res.tokenizer.pad_token_id or res.tokenizer.eos_token_id,
                        streamer=streamer,
                        stopping_criteria=StoppingCriteriaList([_Cancelled(cancel)]),
                    )

                    gen_error: list[BaseException] = []

                    def run_generate() -> None:
                        try:
                            with torch.inference_mode():
                                res.model.generate(**kwargs)
                        # Broad on purpose: an escaping exception here would
                        # strand the streamer and hang the reader below.
                        except BaseException as exc:  # noqa: BLE001
                            gen_error.append(exc)

                    gen = threading.Thread(target=run_generate, daemon=True)
                    gen.start()
                    for chunk in streamer:
                        q.put(chunk)
                    gen.join()
                    if gen_error:
                        q.put(gen_error[0])
            # Broad on purpose: this worker owns the engine lock, and any
            # exception it fails to catch would leak that lock permanently.
            except BaseException as exc:  # noqa: BLE001
                q.put(exc)
            finally:
                q.put(done)

        threading.Thread(target=worker, daemon=True).start()

        try:
            while True:
                item = q.get()
                if item is done:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            # Consumer went away (or we raised). Signal the model to stop at the
            # next token. The worker then finishes on its own and releases the
            # lock in its `finally`; the queue is unbounded, so it can never
            # block writing the tail nobody will read.
            cancel.set()

    def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        with self._lock:
            res = self.ensure(model)
            enc = res.tokenizer(
                texts, padding=True, truncation=True, max_length=8192, return_tensors="pt"
            ).to("cuda:0")
            with torch.inference_mode():
                out = res.model(**enc)
            # bge-m3 and the BERT-family retrievers use CLS pooling, then L2 normalize.
            cls = out.last_hidden_state[:, 0]
            cls = torch.nn.functional.normalize(cls, p=2, dim=-1)
            return cls.float().cpu().tolist()

    # -- helpers -----------------------------------------------------------

    def _encode(self, res: Resident, messages: list[dict]):
        text = res.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return res.tokenizer(text, return_tensors="pt").to("cuda:0")

    def status(self) -> dict:
        free, total = torch.cuda.mem_get_info() if torch.cuda.is_available() else (0, 0)
        return {
            "cuda_available": torch.cuda.is_available(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "vram_total_gb": round(total / 1024**3, 2),
            "vram_free_gb": round(free / 1024**3, 2),
            "vram_used_gb": round((total - free) / 1024**3, 2),
            "resident_model": self._resident.spec.alias if self._resident else None,
        }


engine = Engine()


async def run_blocking(fn, *args):
    """Push blocking torch work off the event loop."""
    return await asyncio.to_thread(fn, *args)
