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
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

STUDENT = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"
TEACHER = "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
SEED, LENGTH, STEPS = 42, 4096, 5


def decision_rows(tokenizer):
    """Fixed-width routing decisions. Keep the latest history, prompt header and complete answer."""
    rng = random.Random(SEED)
    header = tokenizer.encode("<|im_start|>user\nRecent route costs in minutes\n", add_special_tokens=False)
    rows = []
    for _ in range(STEPS + 1):
        history = "".join(f"{i}  {rng.sample(range(10, 99), 4)}\n" for i in range(400))
        costs = rng.sample(range(10, 99), 4)
        query = f"\nCurrent costs for routes 0 through 3 are {costs}. Reply with the cheapest route number."
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": query}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        suffix = tokenizer.encode(prompt.removeprefix("<|im_start|>user\n"), add_special_tokens=False)
        answer = tokenizer.encode(str(costs.index(min(costs))) + tokenizer.eos_token, add_special_tokens=False)
        width = LENGTH - len(header) - len(suffix) - len(answer)
        ids = header + tokenizer.encode(history, add_special_tokens=False)[-width:] + suffix + answer
        if len(ids) != LENGTH or len(answer) != 2:
            raise ValueError("Unexpected decision or context length")
        rows.append({"input_ids": ids, "attention_mask": [1] * LENGTH, "labels": [-100] * (LENGTH - 2) + answer})
    return rows


def load_model(name, revision):
    return AutoModelForCausalLM.from_pretrained(
        name, revision=revision, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa", use_cache=False
    )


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
        student_model=load_model(*STUDENT),
        teacher_model=load_model(*TEACHER),
        processing_class=tokenizer,
        teacher_tokenizer=AutoTokenizer.from_pretrained(TEACHER[0], revision=TEACHER[1]),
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
