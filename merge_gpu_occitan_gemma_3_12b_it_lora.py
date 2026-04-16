import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL    = "google/gemma-3-12b-it"
LORA_PATH     = "./occitan-gemma-3-12b-it-lora"
MERGED_OUTPUT = "./occitan-gemma-3-12b-it-lora-merged"

print("Loading base model on GPU...")
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    dtype=torch.float16,
    device_map="cuda",
)

print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(model, LORA_PATH)

print("Merging LoRA into base model...")
model = model.merge_and_unload()
torch.cuda.empty_cache()

print("Saving merged model...")
model.save_pretrained(MERGED_OUTPUT, safe_serialization=True)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.save_pretrained(MERGED_OUTPUT)

print(f"Done — merged model saved to {MERGED_OUTPUT}")
