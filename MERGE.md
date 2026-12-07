# MERGE: keeping the Bistro fork current

This fork (`AlekseyCalvin/vllm`, branch `bistro`) carries what upstream vLLM lacks for
Bistro's remote engine. It is a thin layer over upstream `main`: merge often, keep the diff small.

## Remotes

```bash
git remote add origin https://github.com/vllm-project/vllm.git   # upstream
git remote add fork  https://github.com/AlekseyCalvin/vllm.git   # this fork
```

## Merge upstream

```bash
git fetch origin main
git checkout bistro
git merge origin/main          # resolve conflicts in the files below
```

The fork's own changes are the `BISTRO`-marked blocks in:

- `vllm/models/inkling2/quant_config.py` - FP16 activations, minimum capability 75;
- `vllm/models/inkling2/nvidia/attention.py` - FP16 KV cache on every capability;
- `vllm/models/inkling2/nvidia/loop.py` - the message controller runs in the model dtype;
- `vllm/models/inkling2/nvidia/dspark.py` - the LM-head dtype check accepts FP16;
- `vllm/models/inkling/nvidia/sconv_swa_attn.py` - the shared short-conv state cache accepts FP16 as well as BF16;
- `vllm/models/inkling2/nvidia/ops/*.py` - `if PDL:` guards around programmatic dependent launch
  (`ops/pdl.py` is the switch: Hopper and up waits, below it the kernels run in issue order).

After a merge, check that each `BISTRO` block survived:

```bash
git grep -n "if PDL:" -- vllm/models/inkling2/nvidia/ops | wc -l   # 24 guards
git grep -n "get_min_capability" -- vllm/models/inkling2/quant_config.py
```

## Rebuild the wheel

Never compile CUDA on Colab. Build a Python-only wheel against an upstream commit's prebuilt
binaries on a Linux x86-64 host with CUDA 13.0 and Torch 2.14:

```bash
pip install build
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_LOCATION=<the upstream nightly wheel for your base commit> \
python -m build --wheel --no-isolation
```

The source commit must match the precompiled wheel's commit (`vllm.__version__` names it). Find the
nightly wheel at `https://wheels.vllm.ai/nightly/vllm/`.

## Publish

```bash
gh release create v<version>-bistro dist/vllm-*.whl \
  --title "v<version> bistro" \
  --notes "Bistro fork: SM75 (T4) support for the looped-MoE template. Base: <upstream commit>."
```

Bistro resolves the newest release of this fork first (`vllm_remote.py`,
`VLLM_FLOOR` / `_resolve_wheel`), so a published wheel is picked up with no code change.
