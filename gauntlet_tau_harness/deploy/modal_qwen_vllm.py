"""Serve Qwen3.6-Coder as an OpenAI-compatible vLLM endpoint on Modal.

Deploy:
    modal deploy gauntlet_tau_harness/deploy/modal_qwen_vllm.py

Modal prints a URL like:
    https://<you>--qwen-coder-vllm-serve.modal.run
The teacher's base_url is that URL + "/v1".

Auth: the endpoint requires the API key stored in the `vllm-api-key` Modal secret
(env var VLLM_API_KEY). Put the SAME value in your shell as MODAL_API_KEY so the
teacher can call it.
"""
import modal

# --- adjust these two to your model/GPU ------------------------------------ #
MODEL_REPO = "Qwen/Qwen3-Coder-Next"  # exact HF repo id; ALSO the `model` value in config.yaml
# Multiple smaller GPUs work via tensor parallelism: "TYPE:N". Total VRAM across
# the N cards must hold the model + ~20% KV cache. N should be a power of 2
# (2/4/8) and divide the model's attention heads. Examples:
#   "H100:1"  "A100-80GB:2"  "A100-40GB:4"  "L40S:4"  "L4:8"
GPU = "H100:2"   # 80B total params: ~80GB at fp8 needs >1 card. Single H100 only fits 4-bit AWQ.
# Quantization (cuts VRAM, fine for a verifier-filtered teacher):
#   None    -> full precision
#   "fp8"   -> online, ~half VRAM, near-lossless; needs Hopper/Ada (H100/H200/L40S).
#             Works on the FULL MODEL_REPO, no special checkpoint.
#   "awq" / "gptq" -> 4-bit, ~4x less VRAM; MODEL_REPO must point at an AWQ/GPTQ
#             pre-quantized checkpoint (e.g. a "...-AWQ" repo on HF).
QUANT = "fp8"
# --------------------------------------------------------------------------- #

VLLM_PORT = 8000
TP_SIZE = int(GPU.split(":")[1]) if ":" in GPU else 1  # tensor-parallel = GPU count

# vLLM image. Build on a CUDA *devel* base so nvcc / /usr/local/cuda exist —
# Qwen3-Next JIT-compiles GDN kernels at runtime and needs the CUDA toolkit
# (debian_slim ships only the runtime, which caused "Could not find nvcc").
vllm_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12"
    )
    .pip_install("vllm", "huggingface_hub", "hf_xet")
    # hf_transfer is deprecated/no-op now; Xet high-performance is the new fast path.
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "CUDA_HOME": "/usr/local/cuda"})
)

# Cache HF weights across cold starts so you don't re-download the model.
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)

app = modal.App("qwen-coder-vllm")


@app.function(
    image=vllm_image,
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[modal.Secret.from_name("huggingface")],   # HF_TOKEN
    timeout=4 * 60 * 60,   # big model: give the download plenty of time, no startup clock
)
def download():
    """Pre-pull the full checkpoint into the cache volume so serving never has to
    download under the startup timeout. Run once:
        modal run gauntlet_tau_harness/deploy/modal_qwen_vllm.py::download
    snapshot_download retries through transient resets; this job has no web clock.
    """
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL_REPO, max_workers=8)
    hf_cache.commit()
    print(f"[download] cached {MODEL_REPO} in the hf-cache volume")


@app.function(
    image=vllm_image,
    gpu=GPU,
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[
        modal.Secret.from_name("vllm-api-key"),   # provides VLLM_API_KEY
        modal.Secret.from_name("huggingface"),    # provides HF_TOKEN (auth = higher rate limits)
    ],
    timeout=60 * 60,
    scaledown_window=300,   # keep warm 5 min after last request (older modal: container_idle_timeout)
)
@modal.concurrent(max_inputs=64)   # batch many requests onto one GPU container
@modal.web_server(port=VLLM_PORT, startup_timeout=60 * 60)  # first boot downloads ~160GB
def serve():
    import os
    import subprocess

    cmd = [
        "vllm", "serve", MODEL_REPO,   # served under this id; matches config.yaml `model`
        "--host", "0.0.0.0",
        "--port", str(VLLM_PORT),
        "--api-key", os.environ["VLLM_API_KEY"],
        "--tensor-parallel-size", str(TP_SIZE),   # = GPU count, shards model across cards
        # Cap context: native is 256K, which would reserve a huge KV cache and OOM.
        # Repair prompts are small, so 32K is plenty.
        "--max-model-len", "32768",
        # Qwen3-Next is a new GDN+MoE arch; the torch.compile / CUDA-graph and the
        # FlashInfer GDN JIT paths are where it was crashing. Run eager + Triton GDN
        # to skip both (small throughput cost, fine for batch generation).
        "--enforce-eager",
        "--gdn-prefill-backend", "triton",
        # "--gpu-memory-utilization", "0.92",
    ]
    if QUANT:
        cmd += ["--quantization", QUANT]
    subprocess.Popen(" ".join(cmd), shell=True)
