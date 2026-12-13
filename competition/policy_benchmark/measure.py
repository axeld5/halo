"""One independent Halo teacher-distillation measurement. Run via stdin in the checkout being measured."""

import hashlib
import json
import random
import statistics
import tempfile
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer, set_seed

STUDENT = "thinkingmachines/Inkling-2-Mini", "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
TEACHER = "axel-darmouni/ascension-inkling-kl512", "bb2999527eb7a96a9e73ee8c5eeca6df5f9466f6"
TARGETS = r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
SEED, LENGTH, STEPS = 42, 2048, 5


def decision_rows(tokenizer):
    """Fixed-width game histories with a supervised action and both Inkling turn terminators."""
    rng = random.Random(SEED)
    rows = []
    for _ in range(STEPS + 1):
        history = "".join(f"Turn {i} damage {rng.randrange(1, 25)} block {rng.randrange(1, 15)}\n" for i in range(256))
        damage = rng.sample(range(1, 25), 4)
        menu = "\n".join(f"{i} Deal {value} damage" for i, value in enumerate(damage))
        query = f"\nChoose the strongest attack. Reply with its action ID.\nactions:\n{menu}"
        action = str(damage.index(max(damage)))
        messages = [{"role": "user", "content": history + query}, {"role": "assistant", "content": action}]
        text = tokenizer.apply_chat_template(messages, tokenize=False)
        prefix, suffix = text.split(history)
        answer = tokenizer.encode(action + "<|end_message|>" + tokenizer.eos_token, add_special_tokens=False)
        head = tokenizer.encode(prefix, add_special_tokens=False)
        tail = tokenizer.encode(suffix, add_special_tokens=False)
        width = LENGTH - len(head) - len(tail)
        ids = head + tokenizer.encode(history, add_special_tokens=False)[-width:] + tail
        if len(ids) != LENGTH or len(answer) != 3 or ids[-3:] != answer:
            raise ValueError("Unexpected decision or context length")
        rows.append({"input_ids": ids, "attention_mask": [1] * LENGTH, "labels": [-100] * (LENGTH - 3) + answer})
    return rows


def load_model():
    model = AutoModelForImageTextToText.from_pretrained(
        STUDENT[0], revision=STUDENT[1], dtype=torch.bfloat16, device_map={"": 0}, token=False
    )
    model.config.get_text_config().use_cache = False
    return model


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
    tokenizer = AutoTokenizer.from_pretrained(STUDENT[0], revision=STUDENT[1], token=False)
    tokenizer.pad_token = "<|endoftext|>"
    rows = decision_rows(tokenizer)
    teacher = PeftModel.from_pretrained(load_model(), TEACHER[0], revision=TEACHER[1], is_trainable=False, token=False)
    teacher.eval().requires_grad_(False)
    trainer = td.DistributedTeacherDistillationTrainer(
        student_model=load_model(),
        teacher_model=teacher,
        processing_class=tokenizer,
        teacher_tokenizer=tokenizer,
        train_dataset=Dataset.from_list(rows),
        parallelism_config=ParallelismConfig(),
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules=TARGETS, task_type="CAUSAL_LM"),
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
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": True},
        ),
    )
    model = trainer.model.train()
    # The manual step loop bypasses Trainer.train's checkpoint setup.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    params = [p for p in model.parameters() if p.requires_grad]
    if sum(p.numel() for p in params) != 7_716_864 or any(p.requires_grad for p in teacher.parameters()):
        raise RuntimeError("Unexpected trainable student or teacher parameters")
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
