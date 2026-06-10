"""Serve the fine-tuned repair-coder as an OpenAI-compatible vLLM endpoint.

This is the `student` backend for the live loop (`meta_harness_loop.py`). It serves
the base Qwen2.5-Coder-7B-Instruct with our LoRA adapter loaded on top via vLLM's
native LoRA support — no merge step needed, and you can hot-swap sft <-> dpo by
changing one env var.

Setup (one-time)
----------------
The adapter is already on the `repair-train` volume (train/modal_train.py writes
/out/sft and /out/dpo). The base weights download on first boot into `hf-cache`.
You also need the `vllm-api-key` secret (same value you put in your shell as
MODAL_API_KEY) and the `huggingface` secret (HF_TOKEN):

    modal secret create vllm-api-key VLLM_API_KEY=<any-string>   # if not already created

Deploy
------
    modal deploy gauntlet_tau_harness/deploy/modal_repair_coder_vllm.py

Modal prints a URL like https://<you>--repair-coder-vllm-serve.modal.run .
Put URL + "/v1" into config.yaml at teacher.backends.student.base_url, and set
MODAL_API_KEY in your shell to the vllm-api-key value. Then:

    PY=/Users/tejas/anaconda3/envs/CS348/bin/python
    $PY -m gauntlet_tau_harness.meta_harness_loop --domain retail --task-id 0 --all-defects

Switch sft -> dpo: set ADAPTER below (or the ADAPTER env on the function) to
/vol/out/dpo and redeploy. The served model id stays "repair-coder" either way,
so config.yaml never changes.
"""
import os

import modal

# --- adjust to your model/GPU/adapter -------------------------------------- #
BASE_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"   # the student's base (must match training)
ADAPTER = os.environ.get("ADAPTER", "/vol/out/sft")  # /vol/out/sft or /vol/out/dpo
SERVED_NAME = "repair-coder"                     # request `model`; matches config.yaml
GPU = "H100:1"                                   # 7B bf16 ~14GB; H100/A100-40GB/L40S all fit
MAX_MODEL_LEN = 16384                            # matches training MAX_SEQ_LEN
LORA_RANK = 32                                   # = r in modal_train._add_lora (max-lora-rank >= r)
# --------------------------------------------------------------------------- #

VLLM_PORT = 8000

vllm_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12"
    )
    .pip_install("vllm", "huggingface_hub", "hf_xet")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "CUDA_HOME": "/usr/local/cuda"})
)

hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
train_vol = modal.Volume.from_name("repair-train", create_if_missing=True)  # holds /out/sft, /out/dpo

app = modal.App("repair-coder-vllm")


@app.function(
    image=vllm_image,
    gpu=GPU,
    volumes={"/root/.cache/huggingface": hf_cache, "/vol": train_vol},
    secrets=[
        modal.Secret.from_name("vllm-api-key"),   # VLLM_API_KEY
        modal.Secret.from_name("huggingface"),    # HF_TOKEN
    ],
    timeout=60 * 60,
    scaledown_window=300,   # keep warm 5 min after the last request
)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=VLLM_PORT, startup_timeout=30 * 60)  # first boot pulls the 7B base
def serve():
    import subprocess

    cmd = [
        "vllm", "serve", BASE_MODEL,
        "--host", "0.0.0.0",
        "--port", str(VLLM_PORT),
        "--api-key", os.environ["VLLM_API_KEY"],
        "--max-model-len", str(MAX_MODEL_LEN),
        # Load our LoRA adapter and expose it under SERVED_NAME so requests with
        # model="repair-coder" hit the fine-tuned weights (base stays available
        # under its own id for A/B sanity checks).
        "--enable-lora",
        "--max-lora-rank", str(LORA_RANK),
        "--lora-modules", f"{SERVED_NAME}={ADAPTER}",
    ]
    print(f"[serve] {' '.join(cmd)}")
    subprocess.Popen(" ".join(cmd), shell=True)
