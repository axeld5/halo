"""One independent Halo teacher-distillation measurement. Run via stdin in the checkout being measured."""

import hashlib
import json
import random
import re
import statistics
import tempfile
import time
from pathlib import Path

import torch
from datasets import Dataset
from huggingface_hub import snapshot_download
from peft import LoraConfig, PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, Mxfp4Config, set_seed

STUDENT = "openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee"
TEACHER = "axel-darmouni/ascension-gptoss-kl512", "e566d2a7b7e994b5d6a6c8ce108a50e5993afa56"
SEED, LENGTH, STEPS = 42, 2048, 5


def render_decision(tokenizer, query, action):
    """Render a complete supervised turn with a fixed date so reruns see the same system prompt."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": query}, {"role": "assistant", "content": str(action)}],
        tokenize=False,
        add_generation_prompt=False,
    )
    return re.sub(r"Current date: [0-9-]+", "Current date: 2026-12-13", text, count=1)


def decision_rows(tokenizer):
    """Keep the latest history while preserving the complete template and the short action reply."""
    rng = random.Random(SEED)
    rows = []
    for _ in range(STEPS + 1):
        history = "".join(f"{i}  {rng.sample(range(10, 99), 4)}\n" for i in range(400))
        costs = rng.sample(range(10, 99), 4)
        action = costs.index(min(costs))
        query = f"Recent route costs in minutes\n{{history}}\nCurrent costs for routes 0 through 3 are {costs}. Reply with the cheapest route number."
        full = render_decision(tokenizer, query.format(history=history), action)
        excess = len(tokenizer.encode(full, add_special_tokens=False)) - LENGTH
        past = tokenizer.encode(history, add_special_tokens=False)
        text = render_decision(tokenizer, query.format(history=tokenizer.decode(past[excess:])), action)
        ids = tokenizer.encode(text, add_special_tokens=False)
        answer = tokenizer.encode(str(action) + tokenizer.eos_token, add_special_tokens=False)
        if not 0 < excess < len(past) or len(ids) != LENGTH:
            raise ValueError("History truncation changed the tokenized decision")
        if len(answer) != 2 or ids[-2:] != answer:
            raise ValueError("Expected one action token and one end token")
        rows.append({"input_ids": ids, "attention_mask": [1] * LENGTH, "labels": [-100] * (LENGTH - 2) + answer})
    return rows


def load_model():
    """Load BF16 experts with eager attention to preserve GPT-OSS attention sinks."""
    return AutoModelForCausalLM.from_pretrained(
        STUDENT[0],
        revision=STUDENT[1],
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="eager",
        experts_implementation="grouped_mm",
        quantization_config=Mxfp4Config(dequantize=True),
        use_cache=False,
    )


def load_teacher():
    """Load the pinned policy adapter on its own frozen copy of the exact student checkpoint."""
    directory = snapshot_download(
        TEACHER[0], revision=TEACHER[1], allow_patterns=["adapter_config.json", "adapter_model.safetensors"]
    )
    config = PeftConfig.from_pretrained(directory)
    if (config.base_model_name_or_path, config.revision) != STUDENT:
        raise ValueError("Teacher adapter does not target the pinned student checkpoint")
    teacher = PeftModel.from_pretrained(load_model(), directory, is_trainable=False)
    return teacher.requires_grad_(False).eval()


def digest(tensors):
    flat = torch.cat([t.detach().flatten().view(torch.uint8) for t in tensors])
    return hashlib.sha256(flat.cpu().numpy().tobytes()).hexdigest()


def measure(output):
    from halo.configs.distillation import TeacherDistillationConfig  # noqa: PLC0415
    from halo.distributed.parallelism_config import ParallelismConfig  # noqa: PLC0415
    from halo.trainers.distillation import teacher_distillation as td  # noqa: PLC0415

    source = Path(td.__file__).resolve()
    if source != Path("halo/trainers/distillation/teacher_distillation.py").resolve():
        raise RuntimeError(f"Imported Halo outside this checkout: {source}")
    set_seed(SEED)
    torch.use_deterministic_algorithms(True)
    tokenizer = AutoTokenizer.from_pretrained(STUDENT[0], revision=STUDENT[1])
    rows = decision_rows(tokenizer)
    trainer = td.DistributedTeacherDistillationTrainer(
        student_model=load_model(),
        teacher_model=load_teacher(),
        processing_class=tokenizer,
        teacher_tokenizer=tokenizer,
        train_dataset=Dataset.from_list(rows),
        parallelism_config=ParallelismConfig(),
        peft_config=LoraConfig(
            r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"
        ),
        args=TeacherDistillationConfig(
            output_dir=output,
            report_to="none",
            save_strategy="no",
            seed=SEED,
            bf16=True,
            max_steps=len(rows),
            per_device_train_batch_size=1,
            max_length=LENGTH,
            learning_rate=1e-4,
            distill_loss="kl_divergence",
            distill_alpha=0.5,
            distill_temperature=1.0,
            use_chunked_distillation_loss=False,
            apply_hard_labels=False,
            gradient_checkpointing=False,
        ),
    )
    model = trainer.model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4)
    initial = digest(params)
    steps = []
    for row in rows:
        batch = {key: torch.tensor([values], device="cuda") for key, values in row.items()}
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = trainer.compute_loss(model, batch)
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated()
        grads = [p.grad for p in params]
        norm = torch.linalg.vector_norm(torch.stack([g.float().norm() for g in grads]))
        if not (torch.isfinite(loss) and torch.isfinite(norm) and norm > 0):
            raise ValueError("Nonfinite loss or invalid gradient")
        steps.append(
            {
                "seconds": elapsed,
                "peak_bytes": peak,
                "loss": loss.item(),
                "grad_norm": norm.item(),
                "gradients": digest(grads),
            }
        )
    final = digest(params)
    if initial == final:
        raise ValueError("No adapter update")
    return {
        "source": hashlib.sha256(source.read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(),
        "uuid": str(torch.cuda.get_device_properties(0).uuid),
        "student": STUDENT,
        "teacher": TEACHER,
        "seed": SEED,
        "length": LENGTH,
        "batch": 1,
        "rows": hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
        "initial": initial,
        "final": final,
        "warmup": steps[0],
        "steps": steps[1:],
        "seconds": statistics.mean(s["seconds"] for s in steps[1:]),
        "peak_bytes": max(s["peak_bytes"] for s in steps[1:]),
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as output:
        print("POLICY_RESULT", json.dumps(measure(output), allow_nan=False))  # noqa: T201
