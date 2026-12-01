"""Chemical information Q&A agent using Qwen for intent parsing and RDKit for calculations."""

import json
import re
from difflib import get_close_matches

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, QED, rdMolDescriptors


MODEL_ID = "Qwen/Qwen3-4B"
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
PROPERTIES = {
    "molecular weight": ("Molecular weight", Descriptors.MolWt),
    "logp": ("LogP (lipophilicity)", Crippen.MolLogP),
    "tpsa": ("Topological polar surface area (TPSA)", rdMolDescriptors.CalcTPSA),
    "hydrogen bond donors": ("Hydrogen-bond donors", Lipinski.NumHDonors),
    "hydrogen bond acceptors": ("Hydrogen-bond acceptors", Lipinski.NumHAcceptors),
    "rotatable bonds": ("Rotatable bonds", Lipinski.NumRotatableBonds),
    "number of rings": ("Rings", Lipinski.RingCount),
    "aromatic rings": ("Aromatic rings", rdMolDescriptors.CalcNumAromaticRings),
}

SYSTEM_PROMPT = """You are an intent parser for a chemistry property calculator.
Return ONLY valid JSON, with this schema:
{"properties":["molecular weight"],"smiles":["CCO"],"unsupported":false}
Use only these property names: molecular weight, logp, tpsa, hydrogen bond donors,
hydrogen bond acceptors, rotatable bonds, number of rings, aromatic rings.
Recognize paraphrases and minor spelling errors. Include every requested property
and every SMILES string, in order. If the user asks for a comparison, include all
eight properties. Never calculate values. If the request is not one of those
properties or a comparison, set unsupported=true. If a follow-up omits a SMILES,
use the remembered SMILES supplied in context when applicable."""

COMMON_WORDS = {
    "a", "about", "also", "and", "are", "aromatic", "as", "at", "be", "bond", "bonds", "calculate",
    "compare", "could", "donor", "donors", "for", "give", "has", "have",
    "he", "how", "i", "if", "in", "is", "it", "logp", "log-p", "molecular", "molecular-weight",
    "molecular-mass", "hydrogen-bond-donors", "hydrogen-bond-acceptors", "rotatable-bonds",
    "aromatic-rings", "number-of-rings", "topological-polar-surface-area", "no", "of", "or", "please",
    "polar", "provide", "ring", "rings", "rotatable", "tell", "the", "to",
    "so", "tpsa", "hbd", "hba", "what", "weight", "with", "would", "you", "do", "h-bond",
    "hydrogen-bond", "acceptor", "acceptors",
    "hydrogen", "surface", "area", "lipophilicity", "hydrophobicity",
    "mass", "mw", "mol", "wght", "lphilicity", "property", "properties",
}


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    dtype = torch.float32 if DEVICE == "cpu" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype).to(DEVICE)
    model.eval()
    return tokenizer, model


def ask_parser(tokenizer, model, prompt, previous_smiles):
    context = f"Remembered SMILES from the previous turn: {previous_smiles or 'none'}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": context + "\nUser request: " + prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(text, return_tensors="pt").to(DEVICE)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=256, do_sample=False)
    answer = tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
    match = re.search(r"\{.*\}", answer, flags=re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
    return {}


def detect_properties(prompt):
    """Fallback property recognition, including common aliases and typos."""
    s = prompt.lower()
    aliases = {
        "molecular weight": ["molecular weight", "molecular-weight", "molecular mass", "molecular-mass",
                             "mol weight", "mol. weight", "weight", "mass", "mw", "wght"],
        "logp": ["logp", "log p", "log-p", "lipophilicity", "hydrophobicity", "partition coefficient",
                 "lphilicity"],
        "tpsa": ["tpsa", "topological polar surface area", "polar surface area"],
        "hydrogen bond donors": ["hydrogen bond donor", "hydrogen-bond donor", "h bond donor", "h-bond donor",
                                 "hbd", "donor count"],
        "hydrogen bond acceptors": ["hydrogen bond acceptor", "hydrogen-bond acceptor", "h bond acceptor", "h-bond acceptor",
                                    "hba", "acceptor count"],
        "rotatable bonds": ["rotatable bond", "rotatable-bond", "rotor count", "rotatable"],
        "number of rings": ["number of rings", "number-of-rings", "ring count", "rings"],
        "aromatic rings": ["aromatic ring", "aromatic-ring"],
    }
    found = []
    for key, terms in aliases.items():
        if any(term in s for term in terms):
            found.append(key)
    # Catch one-character misspellings in longer property words, e.g. "wght".
    tokens = re.findall(r"[a-z]+", s)
    for token in tokens:
        for key, words in {
            "molecular weight": ["weight", "wght"],
            "logp": ["lipophilicity", "hydrophobicity"],
            "tpsa": ["tpsa"],
            "hydrogen bond donors": ["donors"],
            "hydrogen bond acceptors": ["acceptors"],
            "rotatable bonds": ["rotatable"],
            "number of rings": ["rings"],
            "aromatic rings": ["aromatic"],
        }.items():
            if key not in found and get_close_matches(token, words, n=1, cutoff=0.82):
                found.append(key)
    # "Aromatic rings" is its own requested descriptor, not implicitly a
    # request for the total ring count as well.
    if "aromatic rings" in found and not re.search(
        r"\b(ring count|number of rings|total rings|all rings)\b", s
    ):
        found = [key for key in found if key != "number of rings"]
    if re.search(r"\b(compare|comparison|versus|vs\.?)\b", s):
        return list(PROPERTIES)
    return found


def valid_smiles(value):
    value = str(value).strip().strip("`'\".,;:!?")
    if not value:
        return None
    try:
        mol = Chem.MolFromSmiles(value)
        return (value, mol) if mol is not None else None
    except Exception:
        return None


def extract_smiles(prompt, llm_smiles):
    found = []
    llm_candidates = list(llm_smiles) if isinstance(llm_smiles, list) else []
    # Candidate tokens are validated by RDKit, so prose is not treated as a molecule.
    text_candidates = re.findall(r"(?<!\w)[A-Za-z0-9@+\-\[\]()=#$\\/%\.]+", prompt)
    for candidate, from_llm in [
        *((candidate, True) for candidate in llm_candidates),
        *((candidate, False) for candidate in text_candidates),
    ]:
        candidate = str(candidate).strip().strip("`'\".,;:!?")
        if candidate.lower() in COMMON_WORDS:
            continue
        if not from_llm:
            has_smiles_syntax = bool(re.search(r"[0-9@+\-\[\]()=#$\\/%\.]", candidate))
            conventional_atom = bool(re.fullmatch(r"(?:[A-Z]{1,}|[A-Z][a-z]?)", candidate))
            if not (has_smiles_syntax or conventional_atom):
                continue
        parsed = valid_smiles(candidate)
        if parsed and parsed[0] not in [item[0] for item in found]:
            found.append(parsed)
    return found


def has_invalid_smiles(prompt, llm_smiles):
    """Catch invalid SMILES-looking inputs before conversational memory can mask them."""
    candidates = [(str(value), True) for value in llm_smiles] if isinstance(llm_smiles, list) else []
    text_candidates = re.findall(r"(?<!\w)[A-Za-z0-9@+\-\[\]()=#$\\/%\.]+", prompt)
    candidates.extend((value, False) for value in text_candidates)
    for candidate, from_llm in candidates:
        candidate = candidate.strip().strip("`'\".,;:!?")
        if (not candidate or candidate.lower() in COMMON_WORDS
                or re.fullmatch(r"\d+(?:\.\d+)?", candidate)):
            continue
        syntax = bool(re.search(r"[0-9@+\-\[\]()=#$\\/%\.]", candidate))
        conventional_atom = bool(re.fullmatch(r"(?:[A-Z]{1,}|[A-Z][a-z]?)", candidate))
        if from_llm or syntax or conventional_atom:
            if valid_smiles(candidate) is None:
                return True
    return False


def format_value(value):
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def main():
    print(f"Loading {MODEL_ID} on {DEVICE}. The first run downloads the model.")
    tokenizer, model = load_model()
    previous_smiles = None
    previous_properties = []

    while True:
        try:
            prompt = input("\nPrompt (type 'quit' to exit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if prompt.lower() in {"quit", "exit"}:
            break
        if not prompt:
            continue

        parsed = ask_parser(tokenizer, model, prompt, previous_smiles)
        properties = parsed.get("properties", [])
        if not isinstance(properties, list):
            properties = []
        properties = [p.lower().strip() for p in properties if isinstance(p, str)]
        properties = [p for p in properties if p in PROPERTIES]
        if not properties:
            properties = detect_properties(prompt)

        llm_smiles = parsed.get("smiles", [])
        if has_invalid_smiles(prompt, llm_smiles):
            print("Please provide a valid SMILES string.")
            continue
        molecules = extract_smiles(prompt, llm_smiles)
        follow_up = bool(re.search(r"\b(and|also|how about|what about|same|instead|that one)\b",
                                   prompt.lower()))
        if not properties and previous_properties and follow_up:
            properties = previous_properties[:]
        if not molecules and previous_smiles and properties and follow_up:
            remembered = valid_smiles(previous_smiles)
            if remembered:
                molecules = [remembered]

        unsupported = parsed.get("unsupported", False)
        if unsupported:
            print("I can answer questions about molecular weight, logP, TPSA, "
                  "hydrogen-bond donors/acceptors, rotatable bonds, rings, and aromatic rings.")
            continue
        if not properties:
            print("I can answer questions about molecular weight, logP, TPSA, "
                  "hydrogen-bond donors/acceptors, rotatable bonds, rings, and aromatic rings.")
            continue
        if not molecules:
            print("Please provide a valid SMILES string.")
            continue

        previous_smiles = molecules[-1][0]
        previous_properties = properties[:]
        if len(molecules) > 1:
            properties = list(PROPERTIES)

        labels = [PROPERTIES[p][0] for p in properties]
        if len(molecules) > 1:
            print("\nProperty comparison (values calculated with RDKit):")
            print("Property".ljust(42) + "".join(smiles.ljust(18) for smiles, _ in molecules))
            print("-" * (42 + 18 * len(molecules)))
            for prop, label in zip(properties, labels):
                getter = PROPERTIES[prop][1]
                values = [format_value(getter(mol)) for _, mol in molecules]
                print(label.ljust(42) + "".join(value.ljust(18) for value in values))
        else:
            smiles, mol = molecules[0]
            print(f"\nFor SMILES {smiles}:")
            for prop, label in zip(properties, labels):
                value = PROPERTIES[prop][1](mol)
                unit = " g/mol" if prop == "molecular weight" else (
                    " Å²" if prop == "tpsa" else ""
                )
                print(f"  {label}: {format_value(value)}{unit}")


if __name__ == "__main__":
    main()
