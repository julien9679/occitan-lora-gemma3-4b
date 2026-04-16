"""
Structured evaluation script for Occitan LoRA on Gemma 3 12b
"""

import torch
import json
import datetime
import sys
import re
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

class Tee:
    """Write to both stdout and a file simultaneously."""
    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout
    def write(self, data):
        self.file.write(data)
        self.stdout.write(data)
    def flush(self):
        self.file.flush()
        self.stdout.flush()
    def close(self):
        self.file.close()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE_MODEL  = "google/gemma-3-12b-it"
LORA_PATH   = "./occitan-gemma-3-12b-it-lora"
OUTPUT_LOG  = f"./evallogs/result-eval-gemma-3-12b-it-lora-{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"

MAX_NEW_TOKENS      = 300
SAMPLES_PER_PROMPT  = 3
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
        # Distinctive literary Occitan markers
        "watch_for": [
            # Discourse connectors specific to literary Occitan
            "pasmens", "pr'amor", "atal que", "çò que", "benlèu que",
            # Authentic preterit forms (not present in casual speech)
            "prenguèt", "sortiguèt", "venguèt", "caminèt", "s'acaminèt",
            # Literary imperfect forms
            "fasiá", "veniá", "podiá", "voliá", "sabiá",
            # Vocabulary rare enough to signal corpus absorption
            "bartàs", "bartasses", "ostal", "fenestron", "teulat",
            "garric", "garrigue", "aubèrga", "casau",
        ],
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
        "watch_for": [
            "resolucion", "ensenhament", "lenga", "occitana",
            "mesura", "politica", "malgrat", "pasmens",
            "dempuèi", "segon", "foguèt adoptada", "prevei",
            "sostenir", "renfòrçar", "promòure", "territòri",
            "formacion", "professors", "escòlas",
        ],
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
        "score_fn": "correction",   # signals special scoring
        "watch_for": [],            # unused when score_fn is set
        "watch_against": [],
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
        "watch_for": [
            "occitan", "lenga", "ensenhament", "escòla", "escòlas",
            "malgrat", "pasmens", "segon", "dempuèi", "totjorn",
            "marginala", "limitat", "professors", "formacion",
            "transmission", "generacion", "politica", "mesura",
            "association", "volontat", "sostenement", "promòure",
        ],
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


PREAMBLE_PATTERNS = [
    r"(?i)^(certan|certament|certament!|benlèu que|aquí|segur que si|d'acòrdi|ok[,!]|absolut)",
    r"(?i)(aquí.*version[s]?|vau assajar|aquí.*continuacion|versió.*literari|opción \d|version [AB])",
    r"(?i)(ai pas cap d'informacion|siáu pas segur|poirai plus ajudar|soi pas estat entrenat)",
    r"(?i)^(observacion[s]?|remarca[s]?)\s*:",
    r"(?i)(aquí.*doas versions|aquí.*dos exemples|aquí.*tres exemples)",
    r"(?i)(te contarai|vos explicarai|vau vos ofrir)",
]


RUNAWAY_MARKERS = [
    r"\n>\s",
    r"\n\n[A-Z][a-z]+ [A-Z][a-z]+:",
    r"Ieu siáu pas un modèl",
    r"Ieu siáu pas (estat|capable)",
    r"Ieu siáu estada? entrenat",
    r"Anem jogar a autra causa",
    r"- E ben, te vau dire consí",
    r"\n\nL'instrument pus popular",
    # New patterns from recent runs
    r"Ieu t'ai comprada",
    r"Me siás pas estat plan",
    r"\(De \*[A-Z]",                    # fake citation like (De *Terre et Racines*)
    r"Es aquò normal\?",                # rhetorical break from journalistic register
    r"Siás pregats? de me donar",       # model asking for feedback
    r"OpenAI",                          # model claiming wrong origin
    r"faguère aquò\. Aquela responsa",  # OpenAI hallucination pattern
    r"\n\nOccitània es estada nomenada", # history lecture runaway
    r"Alara donc, podèm començar",      # meta-commentary restart
]


# Standard Lengadocian forms (grafia classica)
LENGADOCIAN_STANDARD = {
    # --- Articles and contractions ---
    "lo", "la", "los", "las", "l'",
    "del", "dels", "al", "als",
    "pel", "pels", "per la", "per las",

    # --- Subject pronouns ---
    "ieu", "tu", "el", "ela", "nos", "vos", "eles", "elas",

    # --- Object pronouns ---
    "me", "te", "li", "nos", "vos", "se",

    # --- Demonstratives ---
    "aquel", "aquela", "aquels", "aquelas",
    "aqueste", "aquesta", "aquestes", "aquestes",
    "çò", "aquò",

    # --- Common prepositions ---
    "sus", "jos", "entre", "davant", "darrièr",
    "après", "abans", "amb", "sens", "fins",
    "dempuèi", "entorn", "vèrs", "cap a",

    # --- Conjunctions and discourse ---
    "mas", "pasmens", "atal", "doncas", "pr'amor",
    "benlèu", "gaireben", "totjorn", "brica", "quand",
    "ont", "car", "puèi", "alara", "doncas",
    "çò que", "pr'aquò", "mai que",

    # --- High-frequency verbs — imperfect ---
    "èra", "aviá", "fasiá", "veniá", "disiá", "podiá",
    "voliá", "sabiá", "caliá", "anava", "portava",
    "fasiàn", "èran", "avián", "podián", "voliàn",

    # --- High-frequency verbs — preterit ---
    "anèt", "venguèt", "prenguèt", "diguèt", "faguèt",
    "sortiguèt", "caminèt", "tornèt", "partiguèt",
    "comprèt", "levèt", "agachèt", "pausèt",
    "venguèron", "faguèron", "anèron", "diguèron",

    # --- High-frequency verbs — present ---
    "es", "son", "a", "an", "vai", "van",
    "fa", "fan", "ditz", "dizon", "pren", "prenan",

    # --- Common nouns (Lengadocian material culture) ---
    "ostal", "ostals", "camin", "camins", "vilatge",
    "glèisa", "plaça", "mercat", "riu", "montanha",
    "tèrra", "solelh", "luna", "nuèch", "jorn",
    "matin", "vèspre", "ser", "femna", "òme",
    "enfant", "enfants", "paire", "maire",
    "fenestra", "fenestron", "teulat", "portal",
    "camp", "camps", "vinha", "vinhas", "garric",
    "bartàs", "bartasses", "aubèrga", "casau",

    # --- Common adjectives ---
    "grand", "granda", "pichon", "pichona",
    "vièlh", "vièlha", "nòu", "nòva",
    "long", "longa", "cort", "corta",
    "plan", "lèu", "mai", "mens", "tan",

    # --- Literary/discourse markers ---
    "atal", "pasmens", "dempuèi", "totjorn",
    "gaireben", "benlèu", "pr'amor", "pr'aquò",
    "masque", "ça que là", "de mai",
}


# Non-standard forms that should not appear in coherent Lengadocian
NON_LENGADOCIAN = {
    # --- Provençal possessives ---
    "sieu", "siá",         # lo sieu/la siá (Catalan/Provençal)

    # --- Catalan forms ---
    "però", "també", "molt", "perquè", "llavors",
    "doncs", "així", "quan",   # note: quand is standard Oc, quan is Cat
    "aquest", "aquesta",        # note: aqueste/a is standard Oc
    "aquí",                     # note: aicí/aquí — aquí is Cat-adjacent
    "amb",                      # careful — this IS valid Oc in some regions

    # --- French forms ---
    "mais", "donc", "très", "était", "avait",
    "les", "des", "dans", "sur", "avec",
    "selon", "malgré",          # French spellings of Oc words

    # --- Spanish/Italian bleed ---
    "también", "pero", "molto",

    # --- Forms inconsistent with grafia classica ---
    "canteu",    # Catalan conjugation
    "teniu",     # Catalan
    "podeu",     # Catalan
    "parleu",    # Catalan

    # --- Non-standard verbal endings seen in outputs ---
    "fazia",     # Catalan-adjacent imperfect instead of fasiá
    "tenia",     # instead of teniá
    "venia",     # instead of veniá (without accent = non-standard)
}


# Forms characteristic of Provençal, not standard Lengadocian grafia classica
# In Lengadocian: lo/la/los/las, del/dels, al/als
PROVENCAL_FORMS = {
    # Provençal plural articles (Lengadocian uses los/las)
    "lei",   # Provençal plural article
    "leis",  # Provençal plural article before vowel
    "lis",   # Provençal variant
    # Provençal contractions (Lengadocian uses del/dels/al/als)
    "dau",   # de lo -> del in Lengadocian
    "dei",   # de los/de las -> dels/de las in Lengadocian
    "deis",  # de los before vowel
    "au",    # a lo -> al in Lengadocian
    "aus",   # a los -> als in Lengadocian
    # Provençal possessives (Lengadocian uses nòstres/vòstres)
    "nòstri",
    "vòstri",
    # Provençal reflexive/possessive si used in place of se/son/sa
    # (careful — 'si' as conditional exists in Lengadocian too,
    # but as 3rd person possessive it is Provençal)
}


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

    messages = [
        {"role": "system", "content": "Ès un escritor e grammarista occitan lengadocian. Respon uniquement en occitan lengadocian. Escriu dirèctament lo tèxte demandat, sens cap d'introduccion, de comentari ni d'explicacion sus ton trabalh. Pas de preamble. Pas de version multiplas. Pas de traduccion."},
        {"role": "user", "content": content},
    ]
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


def check_task_completion(text):
    # Check first 200 characters for hedging patterns
    opening = text.strip()[:200]
    for pattern in PREAMBLE_PATTERNS:
        if re.search(pattern, opening):
            return 0
    # Check for very short outputs
    if len(text.strip()) < 80:
        return 0
    # Check for runaway generation — unrelated content after a double newline
    # Heuristic: if the output contains a quoted source or byline pattern mid-text
    if re.search(r"\n>\s*\n", text):
        return 0
    return 1


def score_correction_task(text):
    text_lower = text.lower()

    # The two forms that must appear for a correct answer
    correct_fixes = [
        "son anats", "sòn anats",
        "son tornats", "sòn tornats",
    ]

    # Plausible-sounding but wrong proposals the model frequently makes
    wrong_fixes = [
        "son partits", "son estats", "foguèron anats",
        "an anat", "son retornats", "son venguts",
        "s'an anats", "son tornadas", "foguèron tornats",
    ]

    correct_hits = sum(1 for f in correct_fixes if f in text_lower)
    wrong_hits   = sum(1 for f in wrong_fixes   if f in text_lower)

    if correct_hits >= 2 and wrong_hits == 0:
        return 3   # Both correct forms present, no wrong proposals
    elif correct_hits >= 1 and wrong_hits == 0:
        return 2   # One correct form, no wrong proposals
    elif correct_hits >= 1 and wrong_hits >= 1:
        return 1   # Correct form present but also wrong proposals — confused
    else:
        return 0   # Failed — no correct form found


def strip_runaway(text):
    """Truncate text at the first runaway generation marker."""
    for pattern in RUNAWAY_MARKERS:
        match = re.search(pattern, text)
        if match:
            text = text[:match.start()].strip()
    return text


def score_dialectal_consistency(text):
    words = [w.strip(".,;:!?\"'()[]—«»") for w in text.lower().split()]
    words = [w for w in words if len(w) > 1]  # skip single chars

    if len(words) < 20:
        return None  # Too short to judge

    standard_hits    = sum(1 for w in words if w in LENGADOCIAN_STANDARD)
    nonstandard_hits = sum(1 for w in words if w in NON_LENGADOCIAN)
    provencal_hits   = sum(1 for w in words if w in PROVENCAL_FORMS)

    # Standard density: how many standard markers per 20 words
    density = (standard_hits / len(words)) * 20

    # French/Catalan interference penalised heavily
    penalty = nonstandard_hits * 1.0
    # Provençal forms penalised lightly — wrong dialect but not interference
    penalty += provencal_hits * 0.3

    score = density - penalty
    return round(max(0.0, min(5.0, score)), 1)


def score_output(text, watch_for, watch_against, score_fn=None):
    cleaned = strip_runaway(text)
    text_lower = cleaned.lower()

    completion = check_task_completion(cleaned)
    leaks      = sum(1 for w in watch_against if w.lower() in text_lower)
    dialect    = score_dialectal_consistency(cleaned)

    if score_fn == "correction":
        markers = score_correction_task(cleaned)
    else:
        markers = sum(1 for w in watch_for if w.lower() in text_lower)

    return {
        "task_completion":       completion,
        "occitan_markers":       markers,
        "interference_tokens":   leaks,
        "dialectal_consistency": dialect,
    }


def separator(label=""):
    print(f"\n{'='*70}")
    if label:
        print(f"  {label}")
        print(f"{'='*70}")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    log_path = OUTPUT_LOG.replace(".jsonl", ".log")
    tee = Tee(log_path)
    sys.stdout = tee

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
            lora_score = score_output(lora_out, prompt["watch_for"], prompt["watch_against"], score_fn=prompt.get("score_fn"))
            print(lora_out)
            print(f"  >> Score: {lora_score}")

            base_out = base_score = None
            if i == 0:
                print(f"\n--- Sample {i+1}/{SAMPLES_PER_PROMPT} (BASE, no LoRA) ---")
                base_out   = generate(model, tokenizer, prompt["content"], use_lora=False)
                base_score = score_output(base_out, prompt["watch_for"], prompt["watch_against"], score_fn=prompt.get("score_fn"))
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
    print(f"Full output written to {log_path}")

    separator("SUMMARY  (scores normalized per sample)")
    print(f"{'Category':<45} {'Compl':>6} {'mark/s':>8} {'leak/s':>8} {'dialect':>8} {'Base mk':>8} {'Base lk':>8}")
    print("-" * 100)
    for entry in results:
        n = len(entry["samples"])
        completion_avg = sum(s["lora_score"]["task_completion"]       for s in entry["samples"]) / n
        lora_markers   = sum(s["lora_score"]["occitan_markers"]        for s in entry["samples"]) / n
        lora_leaks     = sum(s["lora_score"]["interference_tokens"]    for s in entry["samples"]) / n
        dialect_scores = [s["lora_score"]["dialectal_consistency"]     for s in entry["samples"]
                          if s["lora_score"]["dialectal_consistency"] is not None]
        dialect_avg    = sum(dialect_scores) / len(dialect_scores) if dialect_scores else "-"
        base_markers   = entry["samples"][0]["base_score"]["occitan_markers"]     if entry["samples"][0]["base_score"] else "-"
        base_leaks     = entry["samples"][0]["base_score"]["interference_tokens"] if entry["samples"][0]["base_score"] else "-"
        dialect_str    = f"{dialect_avg:.1f}" if isinstance(dialect_avg, float) else "-"
        print(f"{entry['category']:<45} {completion_avg:>6.1f} {lora_markers:>8.1f} {lora_leaks:>8.1f} {dialect_str:>8} {str(base_markers):>8} {str(base_leaks):>8}")

    sys.stdout = tee.stdout
    tee.close()


if __name__ == "__main__":
    main()
