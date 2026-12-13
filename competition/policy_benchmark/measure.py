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
from huggingface_hub import snapshot_download
from peft import LoraConfig, PeftConfig, PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer, set_seed

STUDENT = "google/gemma-4-E2B-it", "4adf15748de9e1a0097b6274cee9c15836c41c37"
TEACHER = "axel-darmouni/ascension-gemma-e2b-180k", "e51e12b048cedc6308e6a7a4a5095cc3f09ec1f9"
SEED, LENGTH, STEPS = 42, 2048, 5


def decision_rows(tokenizer):
    """Render a fixed-width history of a four-card score game and the complete winning move."""
    rng = random.Random(SEED)
    rows = []
    for _ in range(STEPS + 1):
        history = "".join(f"Turn {i} scores {rng.sample(range(10, 99), 4)}\n" for i in range(250))
        scores = rng.sample(range(10, 99), 4)
        action = str(scores.index(max(scores)))
        query = f"Score history\n{{history}}Cards 0 through 3 are worth {scores} points. Play the highest scoring card. Reply with its index."
        messages = [
            {"role": "user", "content": query.format(history=history)},
            {"role": "assistant", "content": action},
        ]
        full = tokenizer.apply_chat_template(messages, tokenize=False)
        excess = len(tokenizer.encode(full, add_special_tokens=False)) - LENGTH
        past = tokenizer.encode(history, add_special_tokens=False)
        messages[0]["content"] = query.format(history=tokenizer.decode(past[excess:]))
        text = tokenizer.apply_chat_template(messages, tokenize=False)
        ids = tokenizer.encode(text, add_special_tokens=False)
        answer = tokenizer.encode(action + "<turn|>\n", add_special_tokens=False)
        if not 0 < excess < len(past) or len(ids) != LENGTH:
            raise ValueError("Unexpected decision length after trimming the history")
        if len(answer) != 3 or ids[-3:] != answer:
            raise ValueError("Expected the card index, end of turn and newline")
        rows.append({"input_ids": ids, "attention_mask": [1] * LENGTH, "labels": [-100] * (LENGTH - 3) + answer})
    return rows


def load_model():
    model = AutoModelForImageTextToText.from_pretrained(
        STUDENT[0],
        revision=STUDENT[1],
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="eager",
    )
    model.config.get_text_config().use_cache = False
    return model


def load_teacher():
    """Load the frozen policy and identify its text attention projections for the fresh student adapter."""
    directory = snapshot_download(
        TEACHER[0], revision=TEACHER[1], allow_patterns=["adapter_config.json", "adapter_model.safetensors"]
    )
    config = PeftConfig.from_pretrained(directory)
    # This adapter's card pins the base. Its serialized PEFT revision is null.
    if config.base_model_name_or_path != STUDENT[0] or config.revision not in (None, STUDENT[1]):
        raise ValueError("Incompatible teacher adapter base")
    targets = sorted(config.target_modules)
    if len(targets) != 100 or not all(
        name.startswith("model.language_model.layers.")
        and name.endswith((".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj", ".self_attn.o_proj"))
        for name in targets
    ):
        raise ValueError("Expected only the teacher's text attention projections")
    teacher = PeftModel.from_pretrained(load_model(), directory, is_trainable=False)
    return teacher.requires_grad_(False).eval(), targets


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
    teacher, targets = load_teacher()
    trainer = td.DistributedTeacherDistillationTrainer(
        student_model=load_model(),
        teacher_model=teacher,
        processing_class=tokenizer,
        teacher_tokenizer=tokenizer,
        train_dataset=Dataset.from_list(rows),
        parallelism_config=ParallelismConfig(),
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules=targets, task_type="CAUSAL_LM"),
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
