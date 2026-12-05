# Termination-aware distillation: a simplified re-implementation

**A simplified re-implementation of the method from my CS541 project**, on a toy model, for reading. It is not
the research code in `verlx/` and makes no research claim. It shows three ideas on a one-layer GRU over a 16-token
vocabulary:

- `kd_loss`: `lam * CE + (1 - lam) * KL(teacher || student)` over the full vocabulary (the research code instead
  uses stored top-k teacher scores plus an exact `</think>` bucket and a tail bucket);
- `choose_stop`: rank line-end positions by the teacher's `p(</think>)`, probe the top `c` in position order with a
  verifier, keep the earliest pass as `t*`, log failures as premature stops;
- `shorten`: cut the reasoning after `t*` and keep the closure and answer.

The training test checks one qualitative property on a single toy trace: a student distilled on the shortened trace
from a teacher that stops early puts high probability on `</think>` at the early stop point, while a student trained
with plain SFT on the full trace does not. That is a sanity check of the mechanics, not evidence about real models.

```bash
python -m unittest discover -s examples/termination_kd_demo     # CPU only, under a second
```
