"""
Occitan LoRA fine‑tuning for Gemma 3 12B (OOM‑safe version)
Designed for RTX 3060 12GB
"""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:32"
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.cuda.empty_cache()
import glob
import random
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MODEL_NAME  = "google/gemma-3-12b-it"
OUTPUT_DIR  = "./occitan-gemma-3-12b-it-lora"
DATA_DIR    = "./data"
BLOCK_SIZE  = 384 #384 #512 #worked with 256 didnt with 512
LORA_R      = 8
LORA_ALPHA  = 16

# Repeat multipliers per category
LITERARY_REPEAT     = 1
JOURNALISTIC_REPEAT = 1
GRAMMAR_REPEAT      = 1
ENCYCLOPEDIC_REPEAT = 1

# ---------------------------------------------------------------------------
# Collect and balance files
# ---------------------------------------------------------------------------

def collect_texts():
    literary_files      = sorted(glob.glob(f"{DATA_DIR}/literary/*.txt"))
    journalistic_files  = sorted(glob.glob(f"{DATA_DIR}/journalistic/*.txt"))
    grammar_files       = sorted(glob.glob(f"{DATA_DIR}/grammar/*.txt"))
    encyclopedic_files  = sorted(glob.glob(f"{DATA_DIR}/encyclopedic/*.txt"))

    if not literary_files and not journalistic_files and not grammar_files and not encyclopedic_files:
        raise RuntimeError("No training text files found under ./data/")

    print(f"Literary files:      {len(literary_files)}  x{LITERARY_REPEAT}")
    print(f"Journalistic files:  {len(journalistic_files)}  x{JOURNALISTIC_REPEAT}")
    print(f"Grammar files:       {len(grammar_files)}  x{GRAMMAR_REPEAT}")
    print(f"Encyclopedic files:  {len(encyclopedic_files)}  x{ENCYCLOPEDIC_REPEAT}")

    texts = []

    for path in literary_files:
        with open(path, encoding="utf-8") as f:
            content = f.read().strip()
        if content:
            for _ in range(LITERARY_REPEAT):
                texts.append(content)

    for path in journalistic_files:
        with open(path, encoding="utf-8") as f:
            content = f.read().strip()
        if content:
            for _ in range(JOURNALISTIC_REPEAT):
                texts.append(content)

    for path in grammar_files:
        with open(path, encoding="utf-8") as f:
            content = f.read().strip()
        if content:
            for _ in range(GRAMMAR_REPEAT):
                texts.append(content)

    for path in encyclopedic_files:
        with open(path, encoding="utf-8") as f:
            content = f.read().strip()
        if content:
            for _ in range(ENCYCLOPEDIC_REPEAT):
                texts.append(content)

    random.shuffle(texts)
    print(f"Total text samples after balancing: {len(texts)}")
    return texts

# ---------------------------------------------------------------------------
# Chunk-based tokenisation
# ---------------------------------------------------------------------------

def tokenise_and_chunk(texts, tokenizer):
    eos = tokenizer.eos_token_id

    all_ids = []
    for text in texts:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        all_ids.extend(ids)
        all_ids.append(eos)

    total_blocks = len(all_ids) // BLOCK_SIZE
    all_ids = all_ids[: total_blocks * BLOCK_SIZE]

    chunks = [
        all_ids[i : i + BLOCK_SIZE]
        for i in range(0, len(all_ids), BLOCK_SIZE)
    ]

    print(f"Total tokens: {total_blocks * BLOCK_SIZE:,}")
    print(f"Total chunks: {len(chunks)}")

    dataset = Dataset.from_dict({
        "input_ids": chunks,
        "attention_mask": [[1] * BLOCK_SIZE for _ in chunks],
        "labels": chunks,
    })

    return dataset

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    print("Collecting texts...")
    texts = collect_texts()

    print("Tokenising and chunking...")
    dataset = tokenise_and_chunk(texts, tokenizer)

    print("Loading 4-bit model...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="cuda:0",
        low_cpu_mem_usage=True,
        dtype=torch.float16,
    )

    print("Preparing model...")
    model.config.use_cache = False

    model.enable_input_require_grads()

    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    print("Setting up LoRA...")
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        use_dora=True,
    )

    model = get_peft_model(model, lora_config)

    model.print_trainable_parameters()

    print("Setting training arguments...")
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        gradient_checkpointing=True,
        learning_rate=2e-4,
        num_train_epochs=5,
        warmup_steps=50,
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_steps=200,
        save_total_limit=2,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        torch_compile=False,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        max_grad_norm=1.0,
        optim="paged_adamw_8bit",
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    print("Starting training...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )

    trainer.train()

    print("Saving model...")
    trainer.save_model(OUTPUT_DIR)

    print(f"Model saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
