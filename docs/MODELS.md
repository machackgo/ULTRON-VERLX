# Released model adapters (Hugging Face)

All adapters are LoRA adapters (PEFT) for the 4-bit (NF4) student `Qwen/Qwen3.8-27B` at revision
`1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`. No base weights are duplicated.

| Repository | Contents | Release revision |
|---|---|---|
| [`MOHDMUBASHIR/ULTRON-27B-D2`](https://huggingface.co/MOHDMUBASHIR/ULTRON-27B-D2) | **D2-pilot** final adapter (step 295) and its final resumable checkpoint | `f5e4cd27fc8edcea07ecabee2594eb500f6388d7` |
| [`MOHDMUBASHIR/ULTRON-Pilot-Models`](https://huggingface.co/MOHDMUBASHIR/ULTRON-Pilot-Models) | pilot and engineering runs: C1 training pilot (S, D1, replay-D1), re-pilot (S, D1, replay-D1), H4 arms A/B; final adapters and final resumable checkpoints | `d54d9eb3d990c678e15763a670c381e278cc85c7` |
| [`MOHDMUBASHIR/ULTRON-27B-Intermediate-Adapters`](https://huggingface.co/MOHDMUBASHIR/ULTRON-27B-Intermediate-Adapters) | every saved intermediate adapter of the runs above (41 adapters); optimizer checkpoints not included | `a355551ac53d39a5756c4800aab52a4ddfcd5e69` |

**Not yet released:** the 27B **S and D1 adapters of the registered study runs** (several seed pairs). Their release
waits on a separate custody review that is still open. They will be added here when released.

## Training configuration of the D2-pilot adapter
Read from the checkpoint's stored config:

| Setting | Value |
|---|---|
| Trainer arm | D1 |
| λ | 0.75, so the loss is 0.75 CE + 0.25 bucketed KL |
| τ | 1 |
| `close_weight` | 4/3, applied to the CE weight of the `</think>` target |
| Optimiser | lr 1e-5, AdamW β (0.9, 0.999), no weight decay, no warm-up |
| Steps and batching | 295 steps, one epoch, micro-batch 1, accumulation 1 |
| Gradient clip | 1.0 |
| Seed | 0 |
| LoRA | r 16, α 32, dropout 0, all linear layers |
| Base and precision | NF4 base, BF16 autocast, deterministic mode (`CUBLAS_WORKSPACE_CONFIG=:4096:8`) |
| Placement | two GPUs, host-staged (`split2h`) |

The S pilot runs use arm S (λ = 1, no teacher term) with the same optimiser settings.

## Load an adapter
```python
import torch
from transformers import AutoModelForImageTextToText, BitsAndBytesConfig
from peft import PeftModel

base = AutoModelForImageTextToText.from_pretrained(
    "Qwen/Qwen3.8-27B", revision="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                           bnb_4bit_use_double_quant=True,
                                           bnb_4bit_compute_dtype=torch.bfloat16),
    device_map="auto")
model = PeftModel.from_pretrained(
    base, "MOHDMUBASHIR/ULTRON-27B-D2",
    subfolder="d2pilot-run-p81/D2PILOT/export/d2pilot-p81-pair0/adapter-step000295",
    revision="f5e4cd27fc8edcea07ecabee2594eb500f6388d7")
```

**Pass the base model explicitly.** Each `adapter_config.json` is byte-identical to the original, so its
`base_model_name_or_path` is a cluster path.

## Verify a download
Every repository has a `MANIFEST.tsv` with columns: original path, sha256, bytes, path in repo or alias. To check
the files you downloaded:

```bash
awk -F'\t' 'NR>1{print $2"  "$4}' MANIFEST.tsv | shasum -a 256 -c --ignore-missing
```

## Licences
- **Student-derived parts:** Apache-2.0.
- **Distillation adapters (D1, D2-pilot, replay and H4 arms):** also derivative works of the teacher
  `Qwen/Qwen3.8-Flash-Next-FP8` (revision `236dfdf285828023ca3bcd3f37366c58a3469b13`). The Qwen community licence
  1.0 therefore applies; its notice is in each repository's `NOTICE-teacher-LICENSE.txt`.
