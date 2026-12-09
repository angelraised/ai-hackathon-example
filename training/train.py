"""Supervised LoRA training on the organizer's Russian and Kazakh tutor examples."""

import argparse
import csv
import json
import random
from pathlib import Path

from app.leak import leaks_answer
from app.tutor import DEFAULT_MODEL_ID, ROOT, build_messages, reference_json

MODEL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
SEED = 2026
LORA_MODULES = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|out_proj)"


def prepare_examples(tokenizer, max_length: int, max_examples: int | None):
    with (ROOT / "data" / "train.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    random.Random(SEED).shuffle(rows)

    examples = []
    skipped = {"possible_leak": 0, "over_length": 0}
    for row in rows:
        answer = reference_json(row)
        fields = json.loads(answer)
        student_text = " ".join([fields["diagnosis"], *fields["hint_steps"], fields["check_question"]])
        if leaks_answer(student_text, row["correct_answer"], row["task"]):
            skipped["possible_leak"] += 1
            continue

        prompt = tokenizer.apply_chat_template(
            build_messages(row, []), tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        answer_ids = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
        if len(prompt_ids) + len(answer_ids) > max_length:
            skipped["over_length"] += 1
            continue
        examples.append((prompt_ids + answer_ids, len(prompt_ids)))
    if max_examples is not None:
        examples = examples[:max_examples]
    if not examples:
        raise ValueError("No valid training examples")
    print(f"Training examples: {len(examples)}; excluded: {skipped}", flush=True)
    return examples, skipped


def train(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_ID, revision=MODEL_REVISION)
    examples, skipped = prepare_examples(tokenizer, args.max_length, args.max_examples)
    if args.prepare_only:
        print(f"Token lengths: {min(len(ids) for ids, _ in examples)}–{max(len(ids) for ids, _ in examples)}")
        return

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3_5ForConditionalGeneration

    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    gpu = torch.cuda.is_available() and not args.cpu
    if not gpu:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda:0" if gpu else "cpu")
    dtype = torch.float16 if gpu else torch.float32
    print(f"Device: {torch.cuda.get_device_name(device) if gpu else 'CPU'}", flush=True)

    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        DEFAULT_MODEL_ID, revision=MODEL_REVISION, dtype=dtype,
    ).to(device)
    model = get_peft_model(base, LoraConfig(
        task_type="CAUSAL_LM", r=16, lora_alpha=32, target_modules=LORA_MODULES,
    ))
    model.train()
    model.print_trainable_parameters()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024, enabled=gpu)

    successful_steps = 0
    group_number = 0
    for epoch in range(args.epochs):
        rng.shuffle(examples)
        for start_index in range(0, len(examples), args.accumulation):
            group = examples[start_index:start_index + args.accumulation]
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            for token_ids, start in group:
                tokens = torch.tensor([token_ids], device=device)
                # Only project positions that predict the assistant's JSON and its end token.
                labels = tokens[:, start:]
                with torch.autocast(device_type=device.type, dtype=dtype, enabled=gpu):
                    logits = model(
                        input_ids=tokens[:, :-1], use_cache=False, logits_to_keep=labels.size(1),
                    ).logits
                    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1).float(), labels.flatten())
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                total_loss += loss.detach().item()
                scaler.scale(loss / len(group)).backward()

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=not gpu)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            successful_steps += scaler.get_scale() >= previous_scale
            group_number += 1
            if group_number == 1 or group_number % 10 == 0:
                print(f"Epoch {epoch + 1} | step {group_number} | loss {total_loss / len(group):.4f}", flush=True)

    if not successful_steps:
        raise RuntimeError("No optimizer steps succeeded; refusing to export untrained weights")
    print(f"Successful optimizer steps: {successful_steps}", flush=True)
    merged = model.merge_and_unload(safe_merge=True).to(device="cpu", dtype=torch.float16)
    args.output.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    manifest = {
        "base_model": DEFAULT_MODEL_ID,
        "base_revision": MODEL_REVISION,
        "seed": SEED,
        "training_examples": len(examples),
        "excluded_examples": skipped,
        "epochs": args.epochs,
        "gradient_accumulation": args.accumulation,
        "learning_rate": args.learning_rate,
        "max_length": args.max_length,
        "optimizer_steps": successful_steps,
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(device) if gpu else "CPU",
    }
    (args.output / "training_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    train(parser.parse_args())
