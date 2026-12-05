"""Model-independent inference interface.

A backend turns prompts into raw text. It never sees gold answers (the fake test backend is the
one deliberate exception) and never scores anything: scoring happens later, in a separate step,
from the persisted raw text. This keeps every score recomputable offline.

Contract for ``Backend.generate(requests) -> list[Generation]``:
  - exactly one Generation per Request, same order, same item_id;
  - per-item failures are returned, not raised: finish_reason "timeout" (the wall-clock limit
    gen_cfg["timeout_s"] was hit; any partial text is kept for diagnosis but never scored) or
    "error" (infrastructure failure, e.g. CUDA OOM; the runner retries it);
  - finish_reason "length" means max_new_tokens was reached; that text IS scored, because the
    token budget is part of the frozen protocol and is hardware-independent;
  - raising an exception fails the whole batch; the runner records an error for every item.
Determinism: requests carry a per-item seed derived from (gen seed, item_id, arm), so sampling
does not depend on batch order, sharding or resumption.
"""
from dataclasses import dataclass
from typing import Optional

FINISH_REASONS = ("stop", "length", "timeout", "error")


@dataclass(frozen=True)
class Request:
    item_id: str
    task: str
    prompt: str
    seed: int
    attempt: int


@dataclass(frozen=True)
class Generation:
    item_id: str
    finish_reason: str
    text: Optional[str]
    n_prompt_tokens: Optional[int] = None
    n_output_tokens: Optional[int] = None
    error: Optional[str] = None


class Backend:
    """Base class. Subclasses set ``kind`` and implement ``generate``."""
    kind = "base"
    requires_slurm = False      # True for GPU backends: refuse to run on a login node

    def __init__(self, model_cfg, gen_cfg, context):
        self.model_cfg, self.gen_cfg, self.context = model_cfg, gen_cfg, context

    def hardware(self):
        """Accelerator description recorded in the session provenance."""
        return {}

    def generate(self, requests):
        raise NotImplementedError

    def close(self):
        pass


def backend_class(kind):
    if kind == "fake":
        from .fake import FakeBackend
        return FakeBackend
    if kind in ("hf_nf4", "vllm"):
        raise NotImplementedError(
            f"backend {kind!r} is designed (docs/stage1/B2_EVAL_PIPELINE.md) but not implemented; "
            "it needs GPU validation, which requires explicit approval")
    raise ValueError(f"unknown backend {kind!r}")
