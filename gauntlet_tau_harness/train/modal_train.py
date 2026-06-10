"""Fine-tune Qwen2.5-Coder-7B-Instruct as the repair-coder, on Modal with Unsloth.

Pipeline: 16-bit **LoRA SFT** on sft_code_clean.jsonl, then **DPO** on
dpo_code_clean.jsonl starting from the SFT adapter. Unsloth gives ~2x faster /
~half the VRAM and uses its own Triton kernels, so there's no flash-attn build.
Mirrors deploy/modal_qwen_vllm.py conventions (CUDA-devel image, `hf-cache`
volume, `huggingface` secret).

One-time setup
--------------
    modal secret create huggingface HF_TOKEN=hf_xxx        # if not already created
    modal run gauntlet_tau_harness/train/modal_train.py::upload   # push cleaned jsonl

Train
-----
    modal run gauntlet_tau_harness/train/modal_train.py::sft      # cold-start SFT
    modal run gauntlet_tau_harness/train/modal_train.py::dpo      # later, optional
    modal run gauntlet_tau_harness/train/modal_train.py::run_all  # SFT -> DPO

Outputs land in the `repair-train` volume under /out/sft and /out/dpo. Pull them:
    modal volume get repair-train /out/sft ./qwen-repair-sft
Merge the final adapter to 16-bit for vLLM serving (optional):
    modal run gauntlet_tau_harness/train/modal_train.py::merge
"""
from pathlib import Path

import modal

# --- config ---------------------------------------------------------------- #
BASE_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"   # the student / repair-coder
GPU = "H100:1"                                   # best $/throughput for this size
MAX_SEQ_LEN = 16384                              # p95 example ~13K tokens; near-zero truncation
LOAD_IN_4BIT = False                             # 16-bit LoRA (full-precision base); True = 4-bit QLoRA
EPOCHS = 2

# local cleaned datasets (produced by repair_data/clean_code_dataset.py)
LOCAL_DATA = Path(__file__).resolve().parents[1] / "data" / "training"
SFT_FILE = "sft_code_clean.jsonl"
DPO_FILE = "dpo_code_clean.jsonl"
# the train volume mounts at /vol, and `upload` writes to its /data subdir,
# so inside the container the files live at /vol/data/<file>.
DATA_DIR = "/vol/data"
# --------------------------------------------------------------------------- #

# Unsloth ships prebuilt wheels and uses Triton kernels (no flash-attn source
# build). It pulls its own pinned torch/transformers/trl/peft/bitsandbytes.
train_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12"
    )
    .pip_install(
        "unsloth",
        "unsloth_zoo",
        "datasets>=3.0",
        "huggingface_hub",
        "hf_xet",
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "CUDA_HOME": "/usr/local/cuda"})
)

hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)   # shared model cache
train_vol = modal.Volume.from_name("repair-train", create_if_missing=True)  # /data + /out

app = modal.App("qwen-repair-train")

VOLUMES = {"/root/.cache/huggingface": hf_cache, "/vol": train_vol}
SECRETS = [modal.Secret.from_name("huggingface")]


# --------------------------------------------------------------------------- #
# data upload (runs locally, pushes the two jsonl files into the volume)
# --------------------------------------------------------------------------- #
@app.local_entrypoint()
def upload():
    for fn in (SFT_FILE, DPO_FILE):
        src = LOCAL_DATA / fn
        assert src.exists(), f"missing {src} -- run clean_code_dataset.py first"
        print(f"[upload] {src} -> repair-train:/data/{fn} ({src.stat().st_size/1e6:.1f} MB)")
        with train_vol.batch_upload(force=True) as batch:
            batch.put_file(str(src), f"/data/{fn}")
    print("[upload] done")


# --------------------------------------------------------------------------- #
# shared helpers (run inside the container)
# --------------------------------------------------------------------------- #
def _load_model(path: str):
    """Load `path` (base repo or a saved adapter dir) as a trainable Unsloth model."""
    from unsloth import FastLanguageModel

    model, tok = FastLanguageModel.from_pretrained(
        model_name=path,
        max_seq_length=MAX_SEQ_LEN,
        dtype=None,               # auto: bf16 on Hopper
        load_in_4bit=LOAD_IN_4BIT,
    )
    return model, tok


def _add_lora(model):
    from unsloth import FastLanguageModel

    return FastLanguageModel.get_peft_model(
        model,
        r=32,
        lora_alpha=64,
        lora_dropout=0.0,                       # 0.0 lets Unsloth use its fast path
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        use_gradient_checkpointing="unsloth",   # long-context friendly
        random_state=3407,
    )


# --------------------------------------------------------------------------- #
# stage 1: SFT
# --------------------------------------------------------------------------- #
@app.function(image=train_image, gpu=GPU, volumes=VOLUMES, secrets=SECRETS,
              timeout=6 * 60 * 60)
def sft(data_file: str = SFT_FILE, output_dir: str = "/vol/out/sft",
        init_adapter: str = ""):
    """Cold-start SFT (defaults) OR an expert-iteration round.

    Phase-0 round: pass a merged base+winners file and a fresh output dir, e.g.
      modal run ...::sft --data-file sft_code_iter.jsonl --output-dir /vol/out/sft_iter
    `init_adapter` (optional) continues from a saved adapter instead of the base
    model; default trains a fresh LoRA from the base on the full mixed file, which
    avoids catastrophic forgetting better than fine-tuning winners onto an adapter.
    """
    import unsloth  # import before trl/transformers/peft so all patches apply
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth.chat_templates import get_chat_template, train_on_responses_only

    if init_adapter:
        model, tok = _load_model(init_adapter)   # already carries LoRA
    else:
        model, tok = _load_model(BASE_MODEL)
        model = _add_lora(model)
    tok = get_chat_template(tok, chat_template="qwen-2.5")

    ds = load_dataset("json", data_files=f"{DATA_DIR}/{data_file}", split="train")
    print(f"[sft] {len(ds)} examples from {data_file} -> {output_dir}")

    def fmt(batch):
        texts = [
            tok.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
            for m in batch["messages"]
        ]
        return {"text": texts}

    ds = ds.map(fmt, batched=True, remove_columns=ds.column_names)

    cfg = SFTConfig(
        output_dir=output_dir,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LEN,
        packing=False,                  # examples are long; don't pack
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        optim="adamw_8bit",
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
        seed=3407,
    )

    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)
    # mask the prompt: only the assistant repair JSON contributes to the loss.
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )
    trainer.train()

    model.save_pretrained(output_dir)     # LoRA adapter
    tok.save_pretrained(output_dir)
    train_vol.commit()
    print(f"[sft] adapter saved to repair-train:{output_dir}")


# --------------------------------------------------------------------------- #
# stage 2: DPO (starts from the SFT adapter)
# --------------------------------------------------------------------------- #
@app.function(image=train_image, gpu=GPU, volumes=VOLUMES, secrets=SECRETS,
              timeout=6 * 60 * 60)
def dpo():
    import unsloth  # import before trl/transformers/peft so all patches apply
    from datasets import load_dataset
    from trl import DPOConfig, DPOTrainer
    from unsloth import PatchDPOTrainer

    PatchDPOTrainer()   # must run before the trainer is built

    # load the trainable SFT adapter (its config points back at BASE_MODEL).
    model, tok = _load_model("/vol/out/sft")

    ds = load_dataset("json", data_files=f"{DATA_DIR}/{DPO_FILE}", split="train")
    print(f"[dpo] {len(ds)} pairs")

    cfg = DPOConfig(
        output_dir="/vol/out/dpo",
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=5e-6,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        beta=0.1,
        max_length=MAX_SEQ_LEN,
        max_prompt_length=MAX_SEQ_LEN - 2048,
        optim="adamw_8bit",
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
        seed=3407,
    )

    # ref_model=None -> Unsloth/TRL use the adapter-disabled base as reference.
    trainer = DPOTrainer(model=model, ref_model=None, args=cfg,
                         train_dataset=ds, processing_class=tok)
    trainer.train()

    model.save_pretrained("/vol/out/dpo")
    tok.save_pretrained("/vol/out/dpo")
    train_vol.commit()
    print("[dpo] adapter saved to repair-train:/out/dpo")


# --------------------------------------------------------------------------- #
# smoke test: run the adapter on a sample of bundles and check output validity.
#   modal run gauntlet_tau_harness/train/modal_train.py::smoke --n 8
# NOTE: samples from the TRAIN file, so results are optimistic — this only
# confirms the model emits valid, applicable patches (not generalization).
# --------------------------------------------------------------------------- #
@app.function(image=train_image, gpu=GPU, volumes=VOLUMES, secrets=SECRETS,
              timeout=60 * 60)
def smoke(n: int = 8, adapter: str = "/vol/out/sft"):
    import json
    import random

    from unsloth import FastLanguageModel
    from unsloth.chat_templates import get_chat_template

    model, tok = _load_model(adapter)
    tok = get_chat_template(tok, chat_template="qwen-2.5")
    FastLanguageModel.for_inference(model)

    rows = [json.loads(l) for l in open(f"{DATA_DIR}/{SFT_FILE}")]
    random.seed(0)
    sample = random.sample(rows, min(n, len(rows)))

    REQ = {"diagnosis", "repair_type", "patches"}
    ok_json = ok_keys = ok_applies = 0
    results = []

    for i, r in enumerate(sample):
        msgs = r["messages"]
        prompt_msgs = [m for m in msgs if m["role"] in ("system", "user")]
        ids = tok.apply_chat_template(
            prompt_msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        ).to(model.device)
        out = model.generate(input_ids=ids, max_new_tokens=2560, do_sample=False, use_cache=True)
        gen = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)

        valid = keys = applies = False
        d = None
        try:
            d = json.loads(gen)
            valid = True
            keys = REQ.issubset(d)
            user = json.loads(next(m for m in msgs if m["role"] == "user")["content"])
            files = {f["path"]: f["content"] for f in user.get("relevant_harness_files", [])}
            applies = True
            for p in d.get("patches", []):
                src = files.get(p.get("path"))
                if src is None:
                    applies = False
                    continue
                src_lines = set(src.split("\n"))
                for ln in p.get("unified_diff", "").split("\n"):
                    if ln[:1] in ("-", " ") and not ln.startswith("---") and ln[1:] and ln[1:] not in src_lines:
                        applies = False
                        break
        except Exception:
            pass

        ok_json += valid
        ok_keys += keys
        ok_applies += applies
        cid = r.get("metadata", {}).get("candidate_id", "?")
        print(f"\n===== sample {i}  {cid} =====")
        print(f"valid_json={valid}  has_keys={keys}  diff_applies={applies}")
        if valid:
            print("repair_type:", d.get("repair_type"))
            print("diagnosis  :", str(d.get("diagnosis"))[:220])
        else:
            print("RAW(500):", gen[:500])
        results.append({"candidate_id": cid, "valid_json": valid, "has_keys": keys,
                        "diff_applies": applies, "generation": gen})

    m = len(sample)
    print(f"\n==== SMOKE SUMMARY (n={m}) ====")
    print(f"valid JSON   : {ok_json}/{m}")
    print(f"required keys: {ok_keys}/{m}")
    print(f"diff applies : {ok_applies}/{m}")

    with open("/vol/out/smoke_results.jsonl", "w") as f:
        for x in results:
            f.write(json.dumps(x) + "\n")
    train_vol.commit()
    print("[smoke] full generations saved to repair-train:/out/smoke_results.jsonl")


# --------------------------------------------------------------------------- #
# eval generation: produce one patch per held-out prompt (model loaded ONCE).
# Reads /vol/data/<prompts> (built + uploaded by eval_fixrate.py prep), writes
# /vol/out/<out>. Verification happens locally/free via eval_fixrate.py verify.
#   modal run gauntlet_tau_harness/train/modal_train.py::eval_generate
# --------------------------------------------------------------------------- #
@app.function(image=train_image, gpu=GPU, volumes=VOLUMES, secrets=SECRETS,
              timeout=3 * 60 * 60)
def eval_generate(prompts: str = "eval_prompts.jsonl",
                  out: str = "eval_generations.jsonl",
                  adapter: str = "/vol/out/sft"):
    import json
    import warnings

    from unsloth import FastLanguageModel
    from unsloth.chat_templates import get_chat_template

    warnings.filterwarnings("ignore", category=FutureWarning)  # quiet transformers noise

    model, tok = _load_model(adapter)
    tok = get_chat_template(tok, chat_template="qwen-2.5")
    FastLanguageModel.for_inference(model)

    items = [json.loads(l) for l in open(f"{DATA_DIR}/{prompts}")]
    print(f"[eval_generate] {len(items)} prompts")

    results = []
    for i, it in enumerate(items):
        enc = tok.apply_chat_template(
            it["messages"], tokenize=True, add_generation_prompt=True,
            return_tensors="pt", return_dict=True,
        ).to(model.device)
        o = model.generate(
            **enc, max_new_tokens=4096, do_sample=False, use_cache=True,
            pad_token_id=tok.eos_token_id,
        )
        gen = tok.decode(o[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        results.append({
            "bundle_id": it["bundle_id"], "domain": it["domain"],
            "task_id": it["task_id"], "defect_label": it["defect_label"],
            "generation": gen,
        })
        if (i + 1) % 10 == 0:
            print(f"  generated {i + 1}/{len(items)}")

    with open(f"/vol/out/{out}", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    train_vol.commit()
    print(f"[eval_generate] wrote repair-train:/out/{out}  ({len(results)} rows)")


# --------------------------------------------------------------------------- #
# Phase 0 (expert iteration): sample K patches per prompt at temperature, so the
# verifier downstream can keep the winners. Same prompts file as eval_generate.
#   modal run gauntlet_tau_harness/train/modal_train.py::sample_generate --k 8
# --------------------------------------------------------------------------- #
@app.function(image=train_image, gpu=GPU, volumes=VOLUMES, secrets=SECRETS,
              timeout=4 * 60 * 60)
def sample_generate(prompts: str = "eval_prompts.jsonl",
                    out: str = "sample_generations.jsonl",
                    adapter: str = "/vol/out/sft",
                    k: int = 8, temperature: float = 0.8, top_p: float = 0.95,
                    max_new_tokens: int = 1536):
    import json
    import warnings

    from unsloth import FastLanguageModel
    from unsloth.chat_templates import get_chat_template

    warnings.filterwarnings("ignore", category=FutureWarning)

    model, tok = _load_model(adapter)
    tok = get_chat_template(tok, chat_template="qwen-2.5")
    FastLanguageModel.for_inference(model)

    items = [json.loads(l) for l in open(f"{DATA_DIR}/{prompts}")]
    print(f"[sample_generate] {len(items)} prompts x k={k} (temp={temperature}, "
          f"max_new_tokens={max_new_tokens})")

    results = []
    for i, it in enumerate(items):
        enc = tok.apply_chat_template(
            it["messages"], tokenize=True, add_generation_prompt=True,
            return_tensors="pt", return_dict=True,
        ).to(model.device)
        # one batched call of k return sequences = far faster than k loops.
        # eos_token_id set so well-formed short patches stop early instead of
        # decoding to the cap (the canonical fix is small; ramblers hit the cap
        # and become free-to-discard invalid_json downstream).
        o = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=True,
            temperature=temperature, top_p=top_p, num_return_sequences=k,
            use_cache=True, eos_token_id=tok.eos_token_id,
            pad_token_id=tok.eos_token_id,
        )
        plen = enc["input_ids"].shape[1]
        for s in range(k):
            gen = tok.decode(o[s][plen:], skip_special_tokens=True)
            results.append({
                "bundle_id": it["bundle_id"], "domain": it["domain"],
                "task_id": it["task_id"], "defect_label": it["defect_label"],
                "sample_idx": s, "generation": gen,
            })
        if (i + 1) % 10 == 0:
            print(f"  sampled {i + 1}/{len(items)}")

    with open(f"/vol/out/{out}", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    train_vol.commit()
    print(f"[sample_generate] wrote repair-train:/out/{out}  ({len(results)} rows)")


# --------------------------------------------------------------------------- #
# optional: merge the final adapter into 16-bit weights for vLLM serving
# --------------------------------------------------------------------------- #
@app.function(image=train_image, gpu=GPU, volumes=VOLUMES, secrets=SECRETS,
              timeout=2 * 60 * 60)
def merge(adapter: str = "/vol/out/sft"):
    model, tok = _load_model(adapter)
    model.save_pretrained_merged("/vol/out/merged", tok, save_method="merged_16bit")
    train_vol.commit()
    print("[merge] 16-bit model saved to repair-train:/out/merged")


@app.local_entrypoint()
def run_all():
    sft.remote()
    dpo.remote()
    print("done: SFT -> DPO. Pull with: modal volume get repair-train /out/dpo ./qwen-repair-dpo")
