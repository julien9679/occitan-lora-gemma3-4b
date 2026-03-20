# Occitan LoRA — Gemma 3 4B fine-tuning for Lengadocian

## Introduction

To start with a personal note, I worked on this project partly to become familiar with how training based on an existing model could work on a consumer grade graphics card. The combination of interest in technology and minority language preservation naturally drove me to this outcome.

I researched various LLMs which could fit as the base models. Following some tests, I settled down for Gemma3:4b. I may try with Gemma3:12b in the future after I gather more high quality material. 
My hardware is a GeForce RTX 3060 with 12 GB VRAM.

## Summary

A LoRA fine-tuning project targeting the Lengadocian dialect of Occitan (grafia classica), built on top of [Gemma 3 4B](https://huggingface.co/google/gemma-3-4b-it). The goal is a portable, low-resource model capable of producing fluent Occitan prose across literary, journalistic, and grammatical registers.

---

## Project structure

```
occitan/
├── data/
│   ├── literary/        # Literary prose (.txt)
│   ├── journalistic/    # Press and news texts (.txt)
│   └── grammar/         # Reference grammar texts (.txt)
├── train_gemma_lora.py
├── merge_lora_gpu.py
├── convert_to_gguf.py
└── evaluate_lora.py
```

---

## Corpus design

Training data is split across three categories, each with an independent repeat multiplier that controls its relative weight in the training mix.

| Category | Contents | Default multiplier |
|---|---|---|
| `literary` | Fiction and narrative prose | ×1 |
| `journalistic` | News articles, press texts | ×1 |
| `grammar` | Reference grammar | ×3 |

The grammar multiplier is set higher than the others because the grammar corpus typically consists of a few files extracted from a scanned book that predates modern computing. Repeating it three times aims to bring its effective token count into balance with the other categories. All categories are shuffled together before training.

### Corpus sources

Literary anchors include authors from the early to mid 20th century, in order to respect intellectual property rights. I am looking into legal aspects in order to include more modern and contemporary material. Journalistic texts are drawn primarily from scanned old paper sources and a handful of modern online articles.

---

## Training script — `train_gemma_lora.py`

Reads all `.txt` files from `./data/{literary,journalistic,grammar}/`, applies the repeat multipliers, shuffles, tokenises, and fine-tunes using 4-bit QLoRA.

**Key parameters:**

| Parameter | Value | Notes |
|---|---|---|
| `BLOCK_SIZE` | 1024 | Chunk size in tokens |
| `LITERARY_REPEAT` | 1 | Repeat multiplier for literary files |
| `JOURNALISTIC_REPEAT` | 1 | Repeat multiplier for journalistic files |
| `GRAMMAR_REPEAT` | 3 | Repeat multiplier for grammar files |
| `r` | 32 | LoRA rank |
| `lora_alpha` | 64 | LoRA scaling factor |
| `lora_dropout` | 0.05 | Dropout on LoRA layers |
| `learning_rate` | 2e-4 | |
| `num_train_epochs` | 5 | |
| `per_device_train_batch_size` | 1 | |
| `gradient_accumulation_steps` | 8 | Effective batch size of 8 |

LoRA is applied to all projection layers: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.

The following explanations were summarised by a commercial AI model based on the links they point to. It may be too technical for this readme, but I believe some basic understanding of the technology involved is necessary.

These correspond to the linear layers inside each transformer block. The first four (`q_proj`, `k_proj`, `v_proj`, `o_proj`) are the attention projections — query, key, value, and output. The remaining three (`gate_proj`, `up_proj`, `down_proj`) are the feed-forward (MLP) layers that make up most of the block's parameter count. Targeting all seven gives the adapter maximum coverage of the model's learnable structure, at the cost of more trainable parameters than a minimal attention-only configuration. The PEFT documentation covers the tradeoffs and common patterns for `target_modules` selection: [huggingface.co/docs/peft/package_reference/lora](https://huggingface.co/docs/peft/en/package_reference/lora).

**4-bit quantisation and fp16 training (`BitsAndBytesConfig`)**

The model is loaded in 4-bit integer precision via `BitsAndBytesConfig(load_in_4bit=True)`. This reduces the memory footprint of the frozen base model by roughly 4× compared to fp32, making it possible to run on consumer GPUs. The weights are stored in 4-bit but computations are promoted to fp16 at runtime — this is what `dtype=torch.float16` controls: it sets the working precision for activations and gradient calculations, not the storage format. The LoRA adapter itself is trained entirely in fp16. Gradient checkpointing recomputes activations on the backward pass rather than storing them, which trades compute time for further VRAM savings. The HuggingFace bitsandbytes integration is documented at [huggingface.co/docs/transformers/quantization/bitsandbytes](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes).

**Run:**
```bash
python3 train_gemma_lora.py
```

Output is saved to `./gemma-occitan-lora-v3/`. Previous versions were not refined enough to be uploaded here.

---

## Evaluation script — `evaluate_lora.py`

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

Results are written as JSONL to `./eval_YYYYMMDD_HHMMSS.jsonl` and a normalised summary table is printed to stdout.

**Key parameters:**

| Parameter | Default | Notes |
|---|---|---|
| `MAX_NEW_TOKENS` | 300 | |
| `SAMPLES_PER_PROMPT` | 2 | Base model is only run once (first sample) |
| `TEMPERATURE` | 0.7 | |
| `TOP_P` | 0.9 | |
| `REPETITION_PENALTY` | 1.15 | |

**Run:**
```bash
python3 evaluate_lora.py
```

---

## Merge script — `merge_lora_gpu.py`

Loads the base model and the LoRA adapter, merges the adapter weights into the base model using `merge_and_unload()`, and saves the result as safetensors alongside a copy of the tokenizer. The merged model is a standard Hugging Face model with no PEFT dependency.

Input: `./gemma-occitan-lora-v3/`
Output: `./gemma-occitan-merged/`

Requires enough VRAM to hold the full fp16 model (~8 GB).

**Run:**
```bash
python3 merge_lora_gpu.py
```

---

## GGUF conversion script — `convert_to_gguf.py`

Converts the merged Hugging Face model to GGUF format and produces multiple quantisation levels. Requires `llama.cpp` to be cloned and built in the same directory before running.

**Prerequisites:**
```bash
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp && cmake -B build -DGGML_CUDA=ON && cmake --build build --config Release -j$(nproc)
pip install -r llama.cpp/requirements.txt
```

The script first converts the safetensors to a lossless f16 GGUF, then quantises that base to each target level:

| Quant | Approx. size | Notes |
|---|---|---|
| Q4\_K\_M | ~2.5 GB | Primary target — best quality/size tradeoff |
| Q5\_K\_M | ~3.0 GB | Higher quality, for users with more RAM |
| Q8\_0 | ~4.5 GB | Near-lossless, for power users |
| Q2\_K | ~1.5 GB | Aggressive compression, very constrained hardware |

Input: `./gemma-occitan-merged/`
Output: `./gemma-occitan-gguf/`

**Run:**
```bash
python convert_to_gguf.py
```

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

