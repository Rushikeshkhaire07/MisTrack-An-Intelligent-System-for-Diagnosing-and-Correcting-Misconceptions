"""QLoRA (4-bit) fine-tuning script for MisTrack on a Cloud GPU (e.g. Google Colab T4).

NOTE: Do NOT run this on a CPU-only laptop (Ryzen 5 5500U has no CUDA GPU).
Upload `data/finetune/mistrack_sft_chat.jsonl` to Google Colab (Runtime -> T4 GPU),
then run this script to fine-tune and export a quantized GGUF for Ollama.

Install on Colab:
    pip install -q unsloth trl datasets accelerate bitsandbytes
"""

from __future__ import annotations

import json
from pathlib import Path

BASE_MODEL = "unsloth/Llama-3.2-1B-Instruct-bnb-4bit"  # Use 3B for quality, 1B for fast CPU speed
DATASET_PATH = Path("mistrack_sft_chat.jsonl")
OUTPUT_DIR = Path("mistrack-tutor-lora")
GGUF_DIR = Path("mistrack-tutor-gguf")
MAX_SEQ_LENGTH = 1024


def main() -> None:
    from datasets import Dataset
    from trl import SFTTrainer
    from transformers import TrainingArguments
    from unsloth import FastLanguageModel

    # 1. Load 4-bit base model + attach LoRA adapters
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=16,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    # 2. Load MisTrack chat JSONL dataset and format with model chat template
    raw_rows = [
        json.loads(line)
        for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    formatted = [
        {
            "text": tokenizer.apply_chat_template(
                row["messages"], tokenize=False, add_generation_prompt=False
            )
        }
        for row in raw_rows
    ]
    dataset = Dataset.from_list(formatted)
    print(f"Loaded {len(dataset)} MisTrack fine-tuning examples from {DATASET_PATH}")

    # 3. Train QLoRA adapters
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        dataset_num_proc=2,
        packing=False,
        args=TrainingArguments(
            output_dir=str(OUTPUT_DIR),
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            warmup_steps=10,
            num_train_epochs=4,
            learning_rate=2e-4,
            fp16=True,
            logging_steps=5,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=42,
            report_to="none",
        ),
    )
    trainer.train()

    # 4. Save LoRA adapter + export quantized GGUF for local Ollama
    model.save_pretrained(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))
    model.save_pretrained_gguf(
        str(GGUF_DIR),
        tokenizer,
        quantization_method="q4_k_m",
    )
    print(f"Exported GGUF to {GGUF_DIR}/ — copy it to D:\\Mistrack\\mistrack\\finetune\\")


if __name__ == "__main__":
    main()
