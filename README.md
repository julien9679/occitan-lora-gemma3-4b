# Occitan LoRA — Gemma 3 (4B & 12B) Fine-tuning for Lengadocian

## Introduction

To start with a personal note, I worked on this project partly to become familiar with how training based on an existing model could work on a consumer grade graphics card. The combination of interest in technology and minority language preservation naturally drove me to this outcome.

I researched various LLMs which could fit as the base models. Following some tests, I settled down for Gemma3:4b. Afterwards I moved to Gemma3:12b as well and decided to maintain both, as I found more high quality material. 
My hardware is a GeForce RTX 3060 with 12 GB VRAM.

Please visit my Hugging Face profile page: https://huggingface.co/julienp79

## Summary

A LoRA fine-tuning project targeting the Lengadocian dialect of Occitan (grafia classica), built on top of the Google Gemma 3 family. The goal is a portable, low-resource model capable of producing fluent Occitan prose across literary, journalistic, encyclopedic and grammatical registers.

---

## Project Structure

```
occitan/
├── data/
│   ├── literary/        # Literary prose (.txt)
│   ├── journalistic/    # Press and news texts (.txt)
│   ├── encyclopedic/    # Curated articles (.txt)
│   └── grammar/         # Reference grammar texts (.txt)
├── train_occitan_gemma_3_4b_it_lora.py             # Baseline configuration
├── train_occitan_gemma_3_12b_it_lora.py            # OOM-safe 12B configuration
├── evaluate_occitan_gemma_3_4b_it_lora.py          # Evaluation scripts, linguistic quality
├── evaluate_occitan_gemma_3_12b_it_lora.py         #     arbitrary tests included
├── merge_gpu_occitan_gemma_3_4b_it_lora.py         # Merge scripts
├── merge_gpu_occitan_gemma_3_12b_it_lora.py
├── convert_to_gguf_occitan_gemma_3_4b_it_lora.py   # Convert scripts, to provide GGUF options
└── convert_to_gguf_occitan_gemma_3_12b_it_lora.py
```

---

## Corpus Design

Training data is split across three categories. To balance the dataset, I wanted the grammar category (often smaller in raw token count) to use a higher repeat multiplier, but I eventually settled for equal representations for all. The option is still present in the script, for potential future needs.

| Category | Contents | Default multiplier |
|---|---|---|
| `literary` | Fiction and narrative prose | ×1 |
| `journalistic` | News articles, press texts | ×1 |
| `encyclopedic` | Curated articles | ×1 |
| `grammar` | Reference grammar | ×1 |

---

## Training Configurations

Moving from the 4B to the 12B model required several surgical tweaks to the training parameters to prevent "Out of Memory" (OOM) errors.

### Key Parameter Comparison

| Parameter | Gemma 3 4B | Gemma 3 12B (OOM-Safe) |
|---|---|---|
| **Base Model** | `google/gemma-3-4b-it` | `google/gemma-3-12b-it` |
| **Block Size** | 1024 | 384 |
| **LoRA Rank (r)** | 16 | 8 |
| **LoRA Alpha** | 32 | 16 |
| **Optimizer** | `adamw_torch` (Default) | `paged_adamw_8bit` |
| **Accumulation Steps**| 8 | 16 |
| **Precision** | fp16 | bf16 (if supported) / TF32 |
| **Quantization** | Standard 4-bit | NF4 + Double Quant |

### Optimization Details for 12B

1.  **Memory Paging:** The 12B script utilizes `paged_adamw_8bit`. This optimizer offloads "states" to system RAM if VRAM is exhausted, preventing crashes.
2.  **Context Reduction:** The `BLOCK_SIZE` was reduced from 1024 to 384. Smaller context windows significantly reduce the memory required for activation maps during the forward pass.
3.  **Allocator Tweaks:** The 12B script sets `PYTORCH_CUDA_ALLOC_CONF` to `expandable_segments:True` to reduce VRAM fragmentation.
4.  **Double Quantization:** Uses `bnb_4bit_use_double_quant=True` to save an additional slice of memory by quantizing the quantization constants themselves.

---

## Evaluation scripts

Structured evaluation covering five diagnostic dimensions. For each prompt, the script generates a configurable number of samples from both the LoRA-adapted model and the unmodified base model, then scores each output against two word lists:

- **`watch_for`** — characteristic Lengadocian markers (vocabulary, morphology, orthography)
- **`watch_against`** — interference tokens from French and Catalan

**Evaluation categories:**

| Category | What it tests |
|---|---|
| `continuation_literary` | Sustained literary prose register |
| `continuation_journalistic` | Journalistic register and factual neutrality |
| `grammar_past_tense` | Correct use of preterite and imperfect in narrative |
| `grammar_clitic_pronouns` | Natural clitic pronoun placement |
| `grammar_metalanguage_verb_paradigm` | Conjugation and morphological explanation |
| `grammar_metalanguage_correction` | Error identification and grammatical reasoning |
| `grammar_metalanguage_phonology` | Description of Lengadocian phonological features |
| `lexical_basic_vocabulary` | Core vocabulary not contaminated by French |
| `lexical_false_friends` | Resistance to Catalan lexical interference |
| `register_journalistic_summary` | Factual journalistic summary in correct register |
| `register_literary_description` | Sustained literary description |

---

## Merge & GGUF Conversion

### Merge script

Merges the LoRA adapter weights back into the base model using `merge_and_unload()`. 
*Note: Merging a 12B model requires approximately 24GB of system RAM or a GPU with at least 12GB VRAM if using specific offloading.*

### GGUF conversion script

Converts the merged model to GGUF for use in `llama.cpp` or LM Studio.

| Quant | Approx. size | Notes |
|---|---|---|
| Q4\_K\_M | ~2.5 GB | Primary target — best quality/size tradeoff |
| Q5\_K\_M | ~3.0 GB | Higher quality, for users with more RAM |
| Q8\_0 | ~4.5 GB | Near-lossless, for power users |
| Q2\_K | ~1.5 GB | Aggressive compression, very constrained hardware |

---

## Requirements

Python3 (I used Python 3.11.2, on Debian 12 in this case).
Python packages (install into a virtualenv):

```
torch
transformers
datasets
peft
bitsandbytes
accelerate
```

Along with dependencies, this should be sufficient, but just in case here is the entire pip list for the venv I used:

```
Package                  Version
------------------------ -----------
accelerate               1.12.0
aiohappyeyeballs         2.6.1
aiohttp                  3.9.5
aiosignal                1.4.0
annotated-types          0.7.0
anyio                    4.12.0
attrs                    25.4.0
bitsandbytes             0.49.0
certifi                  2025.11.12
charset-normalizer       3.4.4
click                    8.1.8
contourpy                1.3.3
cycler                   0.12.1
datasets                 4.4.2
dill                     0.4.0
distro                   1.9.0
filelock                 3.20.1
fonttools                4.62.1
frozenlist               1.8.0
fsspec                   2025.10.0
gguf                     0.18.0
h11                      0.16.0
hf-xet                   1.2.0
httpcore                 1.0.9
httpx                    0.28.1
huggingface-hub          0.36.0
idna                     3.11
iniconfig                2.3.0
Jinja2                   3.1.6
jiter                    0.13.0
kiwisolver               1.5.0
markdown-it-py           4.0.0
MarkupSafe               3.0.3
matplotlib               3.10.8
mdurl                    0.1.2
mpmath                   1.3.0
multidict                6.7.0
multiprocess             0.70.18
networkx                 3.6.1
numpy                    1.26.4
nvidia-cublas-cu12       12.8.4.1
nvidia-cuda-cupti-cu12   12.8.90
nvidia-cuda-nvrtc-cu12   12.8.93
nvidia-cuda-runtime-cu12 12.8.90
nvidia-cudnn-cu12        9.10.2.21
nvidia-cufft-cu12        11.3.3.83
nvidia-cufile-cu12       1.13.1.3
nvidia-curand-cu12       10.3.9.90
nvidia-cusolver-cu12     11.7.3.90
nvidia-cusparse-cu12     12.5.8.93
nvidia-cusparselt-cu12   0.7.1
nvidia-nccl-cu12         2.27.5
nvidia-nvjitlink-cu12    12.8.93
nvidia-nvshmem-cu12      3.3.20
nvidia-nvtx-cu12         12.8.90
openai                   2.14.0
packaging                25.0
pandas                   2.2.3
peft                     0.18.0
pillow                   12.1.1
pip                      23.0.1
pluggy                   1.6.0
prometheus_client        0.20.0
propcache                0.4.1
protobuf                 4.25.8
psutil                   7.1.3
pyarrow                  22.0.0
pydantic                 2.12.5
pydantic_core            2.41.5
Pygments                 2.19.2
pyparsing                3.3.2
pytest                   8.3.5
python-dateutil          2.9.0.post0
pytz                     2025.2
PyYAML                   6.0.3
regex                    2025.11.3
requests                 2.32.5
rich                     14.3.3
safetensors              0.7.0
seaborn                  0.13.2
sentencepiece            0.2.1
setuptools               66.1.1
shellingham              1.5.4
six                      1.17.0
sniffio                  1.3.1
sympy                    1.13.1
tokenizers               0.22.1
torch                    2.6.0+cpu
tqdm                     4.67.1
transformers             4.57.3
triton                   3.5.1
typer                    0.15.4
typing_extensions        4.15.0
typing-inspection        0.4.2
tzdata                   2025.3
urllib3                  2.6.2
wget                     3.2
xxhash                   3.6.0
yarl                     1.22.0
```

External dependency for GGUF conversion: [llama.cpp](https://github.com/ggerganov/llama.cpp) — see conversion script section above.

A CUDA-capable GPU is required for training and merging.

---

## Dialect and orthographic scope

All material targets the **Lengadocian** dialect in **grafia classica** (IEO standard). Gascon, Auvergnat, Provençal forms as well as Catalan encountered in source material have been corrected or excluded to retain consistency. French glosses originally present in grammar files have been stripped where they do not serve a contrastive function.
