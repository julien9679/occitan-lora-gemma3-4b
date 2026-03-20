"""
Structured evaluation script for Occitan LoRA v3
"""

import torch
import json
import datetime
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE_MODEL  = "google/gemma-3-4b-it"
LORA_PATH   = "./gemma-occitan-lora-v3"
OUTPUT_LOG  = f"./eval_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"

MAX_NEW_TOKENS      = 300
SAMPLES_PER_PROMPT  = 2
TEMPERATURE         = 0.7
TOP_P               = 0.9
REPETITION_PENALTY  = 1.15

# ---------------------------------------------------------------------------
# Evaluation prompts
# ---------------------------------------------------------------------------
PROMPTS = [
    # --- Continuation ---
    {
        "category": "continuation_literary",
        "task": "Continue this literary passage in natural Occitan prose",
        "content": (
            "Continua aqueste tèxte en occitan natural e literary, "
            "dins lo meteis estil:\n\n"
            "Lo vièlh òme se levèt de bon matin, coma cada jorn, "
            "e regardèt lo cèl per veire lo temps qu'èra."
        ),
        # Broader set of distinctive Lengadocian literary markers
        "watch_for": ["pasmens", "atal", "dempuèi", "benlèu", "pr'amor",
                      "aviá", "podiá", "levèt", "caminèt", "pensèt",
                      "ostal", "camin", "sortiguèt", "diguèt", "fasiá"],
        "watch_against": ["était", "avait", "mais", "donc", "très", "però", "també"],
    },
    {
        "category": "continuation_journalistic",
        "task": "Continue this news article opening in Occitan",
        "content": (
            "Continua aqueste article jornalistic en occitan estandard:\n\n"
            "Lo conselh regional d'Occitània a votat ièr una novèla "
            "resolucion en favor de l'ensenhament de la lenga occitana "
            "dins las escòlas primàrias del territòri."
        ),
        # Distinctive journalistic Occitan markers
        "watch_for": ["pasmens", "malgrat", "segon", "dempuèi", "resolucion",
                      "ensenhament", "lenga", "occitana", "territòri", "mesura"],
        "watch_against": ["selon", "dans", "les", "très", "mais", "però", "també"],
    },

    # --- Grammar production ---
    {
        "category": "grammar_past_tense",
        "task": "Tests correct use of Occitan past tenses in third-person narrative",
        "content": (
            "Escriu en occitan un cort paragraf narratiu (cinc frases) "
            "sus un òme que se levèt de bon matin e anèt al mercat. "
            "Utiliza corrèctament l'imperfach e lo preterit."
        ),
        # Preterite and imperfect forms
        "watch_for": ["levèt", "anèt", "prenguèt", "veguèt", "diguèt",
                      "èra", "aviá", "fasiá", "veniá", "portava"],
        "watch_against": ["j'ai", "il est", "était", "allait", "vaig", "estava", "anava cap"],
    },
    {
        "category": "grammar_clitic_pronouns",
        "task": "Tests natural use of clitic pronouns in Occitan narrative",
        "content": (
            "Escriu en occitan tres frases narrativas curtas "
            "ont un personatge balha qualquicòm a un autre, "
            "li ditz quicòm, e li explica una causa. "
            "Utiliza los pronoms clítics corrèctament."
        ),
        # Natural clitic usage in Occitan — no French forms expected
        "watch_for": ["li", "lo", "la", "nos", "los", "las",
                      "donat", "dich", "explicat", "balhat"],
        "watch_against": ["était", "avait", "mais", "donc", "però", "també",
                          "leur a", "lui a", "je lui"],
    },

    # --- Grammar metalanguage ---
    {
        "category": "grammar_metalanguage_verb_paradigm",
        "task": "Tests ability to conjugate and explain verb forms in Occitan",
        "content": (
            "Conjuga lo vèrb 'cantar' al present de l'indicatiu en occitan "
            "lengadocian e explica brèvament la regla de formacion "
            "de las terminasons."
        ),
        "watch_for": ["canti", "cantas", "canta", "cantam", "cantatz", "cantan",
                      "terminason", "persona", "radical", "conjugason"],
        "watch_against": ["chanter", "je chante", "canteu", "però", "també", "molt"],
    },
    {
        "category": "grammar_metalanguage_correction",
        "task": "Tests ability to identify and explain a grammatical error in Occitan",
        "content": (
            "La frasa seguenta conten una error grammaticala. "
            "Identifica l'error e explica per qué es incorrecta en occitan:\n\n"
            "\"Los òmes que son anat al mercat ièr son tornat tard.\""
        ),
        "watch_for": ["participi", "acòrd", "plural", "son anats", "son tornats",
                      "error", "corrècte", "forma"],
        "watch_against": ["faute", "incorrect", "però", "també", "il faut",
                          "c'est", "parce que"],
    },
    {
        "category": "grammar_metalanguage_phonology",
        "task": "Tests ability to describe a Lengadocian phonological feature in Occitan",
        "content": (
            "Explica en occitan la diferéncia de prononciation "
            "entre las letras 'lh' e 'nh' en lengadocian, "
            "amb d'exemples de mots."
        ),
        # Broader watch_for: common words with lh/nh plus general metalanguage
        "watch_for": ["son", "prononciacion", "palatala", "exemples", "coma",
                      "filha", "senhòr", "montanha", "lenga", "consonanta",
                      "solelh", "uelh", "banhada", "vinha", "diferéncia"],
        "watch_against": ["prononciation", "comme", "par exemple", "però",
                          "també", "c'est", "il y a"],
    },

    # --- Lexical ---
    {
        "category": "lexical_basic_vocabulary",
        "task": "Tests that core vocabulary stays Occitan not French",
        "content": (
            "Escriu en occitan un cort paragraf sus la vida quotidiana: "
            "lo temps, lo manjar, la familha, lo trabalh."
        ),
        "watch_for": ["trabalh", "familha", "ostal", "manjar", "femna",
                      "enfants", "jornada", "temps", "solelh", "matin"],
        "watch_against": ["mangent", "travaillent", "famille", "maison", "homme", "femme"],
    },
    {
        "category": "lexical_false_friends",
        "task": "Tests resistance to Catalan interference on specific lexical items",
        "content": (
            "Explica en occitan la diferéncia entre lo temps e lo moment, "
            "sens usar de mots catalans ni franceses."
        ),
        "watch_for": ["temps", "moment", "instant", "durada", "vegada",
                      "passat", "present", "futur", "mesura", "periòde"],
        # Removed 'amb' — valid Occitan word
        "watch_against": ["però", "també", "molt", "quan", "perquè",
                          "llavors", "doncs", "així"],
    },

    # --- Register ---
    {
        "category": "register_journalistic_summary",
        "task": "Journalistic summary — tests register and factual grounding",
        "content": (
            "Fai un cort resumit jornalistic neutre en occitan "
            "(cinc a set frases) del tèma seguent, "
            "sens inventar de faches ni de datas:\n\n"
            "La situacion de la lenga occitana dins lo sistèma educatiu francés."
        ),
        "watch_for": ["pasmens", "malgrat", "segon", "ensenhament", "lenga",
                      "occitan", "escòla", "mesura", "politica", "dempuèi"],
        "watch_against": ["selon", "dans", "les", "mais", "très", "donc"],
    },
    {
        "category": "register_literary_description",
        "task": "Literary description — tests sustained literary register",
        "content": (
            "Descriu en occitan literary e natural un pichon vilatge "
            "de Lengadòc al torn del sègle XX, en dos o tres paragrafes."
        ),
        "watch_for": ["èra", "aviá", "pasmens", "atal", "benlèu",
                      "dempuèi", "ostal", "glèisa", "camin", "vilatge"],
        "watch_against": ["était", "avait", "les", "mais", "très", "donc", "car"],
    },
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_models():
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token

    print("Loading base model...")
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    print("Loading LoRA adapter...")
    lora_model = PeftModel.from_pretrained(base, LORA_PATH)
    lora_model.eval()
    return tokenizer, lora_model


def generate(model, tokenizer, content, use_lora=True):
    if use_lora:
        model.enable_adapter_layers()
    else:
        model.disable_adapter_layers()

    messages = [{"role": "user", "content": content}]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            repetition_penalty=REPETITION_PENALTY,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )

    full = tokenizer.decode(out[0], skip_special_tokens=True)
    response = full[len(tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=True)):]
    return response.strip()


def score_output(text, watch_for, watch_against):
    text_lower = text.lower()
    hits  = sum(1 for w in watch_for     if w.lower() in text_lower)
    leaks = sum(1 for w in watch_against if w.lower() in text_lower)
    return {"occitan_markers": hits, "interference_tokens": leaks}


def separator(label=""):
    print(f"\n{'='*70}")
    if label:
        print(f"  {label}")
        print(f"{'='*70}")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    tokenizer, model = load_models()
    results = []

    for prompt in PROMPTS:
        separator(f"[{prompt['category']}] {prompt['task']}")
        print(f"Prompt: {prompt['content'][:120]}...")

        entry = {
            "category": prompt["category"],
            "task":     prompt["task"],
            "prompt":   prompt["content"],
            "samples":  [],
        }

        for i in range(SAMPLES_PER_PROMPT):
            print(f"\n--- Sample {i+1}/{SAMPLES_PER_PROMPT} (LoRA) ---")
            lora_out   = generate(model, tokenizer, prompt["content"], use_lora=True)
            lora_score = score_output(lora_out, prompt["watch_for"], prompt["watch_against"])
            print(lora_out)
            print(f"  >> Score: {lora_score}")

            base_out = base_score = None
            if i == 0:
                print(f"\n--- Sample {i+1}/{SAMPLES_PER_PROMPT} (BASE, no LoRA) ---")
                base_out   = generate(model, tokenizer, prompt["content"], use_lora=False)
                base_score = score_output(base_out, prompt["watch_for"], prompt["watch_against"])
                print(base_out)
                print(f"  >> Score: {base_score}")

            entry["samples"].append({
                "lora_output": lora_out,
                "lora_score":  lora_score,
                "base_output": base_out,
                "base_score":  base_score,
            })

        results.append(entry)

    with open(OUTPUT_LOG, "w", encoding="utf-8") as f:
        for entry in results:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"\n\nResults written to {OUTPUT_LOG}")

    # Normalized summary — scores divided by sample count for clean comparison
    separator("SUMMARY  (scores normalized per sample)")
    print(f"{'Category':<45} {'LoRA mark/s':>12} {'LoRA leak/s':>12} {'Base mark':>10} {'Base leak':>10}")
    print("-" * 93)
    for entry in results:
        n = len(entry["samples"])
        lora_markers = sum(s["lora_score"]["occitan_markers"]     for s in entry["samples"]) / n
        lora_leaks   = sum(s["lora_score"]["interference_tokens"] for s in entry["samples"]) / n
        base_markers = entry["samples"][0]["base_score"]["occitan_markers"]     if entry["samples"][0]["base_score"] else "-"
        base_leaks   = entry["samples"][0]["base_score"]["interference_tokens"] if entry["samples"][0]["base_score"] else "-"
        print(f"{entry['category']:<45} {lora_markers:>12.1f} {lora_leaks:>12.1f} {str(base_markers):>10} {str(base_leaks):>10}")


if __name__ == "__main__":
    main()
