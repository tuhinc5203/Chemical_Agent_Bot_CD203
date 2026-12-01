# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
# torch: the deep-learning framework the model runs on.
# transformers: Hugging Face library that gives us the model + tokenizer.
# mcp: client side of the Model Context Protocol; RDKit / PubChem tools live in
#      rdkit_mcp_server.py, which this script launches as a subprocess (with a
#      direct-call fallback if the MCP server cannot start).
#
# Group merge: Tuhin's LLM-parser + MCP + tone pipeline, Anya's MCP fallback,
# SMILES hints and hallucination guard, Awani's JSON retry and whole-token
# SMILES provenance, and Awani/Elliot's molecule comparison feature.
import asyncio
import difflib
import json
import os
import re
import sys
import warnings

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Crippen, Lipinski, QED, rdMolDescriptors
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

RDLogger.DisableLog("rdApp.*")  # keep RDKit parse warnings out of the chat
warnings.filterwarnings("ignore", category=UserWarning)  # harmless torch/transformers notices

# ---------------------------------------------------------------------------
# Model + device configuration
# ---------------------------------------------------------------------------
# The Hugging Face identifier for the model we're going to download and run.
model_id = "Qwen/Qwen3-4B"

# Pick the best available hardware to run the model on:
#   - "mps"  = Apple Silicon GPU (M1/M2/M3 Macs)
#   - "cuda" = NVIDIA GPU
#   - "cpu"  = fallback if neither GPU type is available
device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

# The MCP server script sits next to this file (no hard-coded absolute paths).
MCP_SERVER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rdkit_mcp_server.py")

# ---------------------------------------------------------------------------
# The 8 supported properties
# ---------------------------------------------------------------------------
# Canonical key -> (display name, unit). The order here is the order answers
# are printed in, so the output is identical however the question was phrased.
PROPERTIES = {
    "molecular_weight": ("Molecular weight", "g/mol"),
    "logp": ("logP (lipophilicity)", ""),
    "tpsa": ("Topological polar surface area (TPSA)", "Å²"),
    "h_bond_donors": ("Hydrogen bond donors", ""),
    "h_bond_acceptors": ("Hydrogen bond acceptors", ""),
    "rotatable_bonds": ("Rotatable bonds", ""),
    "ring_count": ("Number of rings", ""),
    "aromatic_ring_count": ("Number of aromatic rings", ""),
}

# Synonyms / abbreviations, used to normalise whatever the LLM writes and by
# the keyword fallback parser. Spelling errors are handled with fuzzy matching.
PROPERTY_ALIASES = {
    "molecular_weight": ["molecular weight", "mol weight", "mol wt", "mw", "molar mass",
                         "molecular mass", "weight", "mass"],
    "logp": ["logp", "log p", "clogp", "lipophilicity", "hydrophobicity", "lipophilic",
             "hydrophobic", "partition coefficient"],
    "tpsa": ["tpsa", "psa", "polar surface area", "topological polar surface area"],
    "h_bond_donors": ["hydrogen bond donors", "h bond donors", "hbd", "donors", "donor"],
    "h_bond_acceptors": ["hydrogen bond acceptors", "h bond acceptors", "hba", "acceptors",
                         "acceptor"],
    "rotatable_bonds": ["rotatable bonds", "rotatable bond", "rotatable", "rotb"],
    "ring_count": ["number of rings", "ring count", "rings", "ring"],
    "aromatic_ring_count": ["aromatic rings", "aromatic ring count", "aromatic ring",
                            "aromatic"],
}

CAPABILITIES_TEXT = (
    "I can only answer these 8 questions about a molecule given as a SMILES string:\n"
    "  1. Molecular weight\n"
    "  2. Lipophilicity / hydrophobicity (logP)\n"
    "  3. Topological polar surface area (TPSA)\n"
    "  4. Number of hydrogen bond donors\n"
    "  5. Number of hydrogen bond acceptors\n"
    "  6. Number of rotatable bonds\n"
    "  7. Number of rings\n"
    "  8. Number of aromatic rings\n"
    "Tips: use a chemical name instead of a SMILES (\"logP of aspirin\"), compare molecules "
    "(\"which has a higher logP, CCO or c1ccccc1?\"), and ask follow-ups like "
    "\"how about for CCO?\" or \"what's its TPSA?\". Type 'reset' to clear memory."
)

ASK_FOR_SMILES_TEXT = (
    "Please provide a valid SMILES string (e.g. CCO for ethanol) so I can answer that."
)

# ---------------------------------------------------------------------------
# System prompts  <-- EDIT ME to change the model's persona / behavior
# ---------------------------------------------------------------------------
# The LLM is used in two places:
#   1) PARSER: turn free text (any phrasing, typos, several questions at once)
#      into strict JSON that the harness routes to MCP tool calls.
#   2) TONE: write a one-line opener/closer that mimics the user's tone. The
#      numbers themselves always come from RDKit, never from the LLM.

# TODO 1: Write a system prompt here giving instructions to the
# AI model on how to handle the user's input.
SYSTEM_PROMPT = '''
You are a request parser for a chemistry assistant. You never answer questions yourself.
You read ONE user message and output ONE JSON object describing what the user wants. Output only JSON, nothing else.

The assistant supports exactly 8 properties. Use these exact keys:
- "molecular_weight": molecular weight, MW, mol. weight, molar mass, mass, weight
- "logp": logP, lipophilicity, hydrophobicity, partition coefficient
- "tpsa": TPSA, topological polar surface area, polar surface area, PSA
- "h_bond_donors": hydrogen bond donors, H-bond donors, HBD
- "h_bond_acceptors": hydrogen bond acceptors, H-bond acceptors, HBA
- "rotatable_bonds": rotatable bonds
- "ring_count": number of rings, ring count, how many rings
- "aromatic_ring_count": number of aromatic rings
If the user asks for "all properties" / "everything" / "full profile", list all 8 keys.
Users make spelling mistakes (e.g. "wght", "lphilicity", "hydrogn donrs", "aromatc rngs"): map them to the closest key.

JSON format:
{"queries": [{"molecule": <string or null>, "kind": "smiles" | "name" | null, "properties": [<keys>]}],
 "unsupported": [<short description of each request that is NOT one of the 8 properties>],
 "refers_to_previous": <true | false>,
 "comparison": null | "higher" | "lower" | "compare"}

Rules:
1. One entry in "queries" per molecule. Pair each property with the molecule it was asked about.
2. "molecule" is copied EXACTLY, character by character, from the user message. Never change letter case, never fix, complete, canonicalize or invent a SMILES. Strip only surrounding punctuation such as . , ; : ! ? quotes.
3. "kind" is "smiles" if the molecule is written as a SMILES string (even an invalid-looking one), or "name" if it is a chemical/drug name such as aspirin, caffeine, ethanol.
4. If properties are asked but no molecule is given in this message, use "molecule": null and "kind": null.
5. If a molecule is given but no property is asked (e.g. "How about for CCO?", "and benzene?"), use "properties": [].
6. "refers_to_previous" is true when the message is a follow-up to an earlier question: "how about ...", "what about ...", "same for ...", "and for ...", or uses "it", "its", "this molecule", "that one", "them".
7. Anything else (other properties like boiling point, toxicity, solubility, general chat, greetings, other topics) goes in "unsupported". If the message has no supported request, "queries" is [].
8. "comparison" is set only when the user asks to compare molecules: "higher" for which is higher/more/greater/larger/heavier, "lower" for which is lower/fewer/less/smaller/lighter, "compare" for a neutral "compare X and Y" / "X vs Y". Otherwise it is null. When comparing, list every compared molecule as its own query with the same properties; if no property is named, use "properties": [].

Examples:
User: Calculate the molecular weight of CC(=O)O and logP of c1ccncc1.
{"queries": [{"molecule": "CC(=O)O", "kind": "smiles", "properties": ["molecular_weight"]}, {"molecule": "c1ccncc1", "kind": "smiles", "properties": ["logp"]}], "unsupported": [], "refers_to_previous": false, "comparison": null}

User: yo whats the mol wght n hydrogn bond donrs for CCN(CC)CC??!!
{"queries": [{"molecule": "CCN(CC)CC", "kind": "smiles", "properties": ["molecular_weight", "h_bond_donors"]}], "unsupported": [], "refers_to_previous": false, "comparison": null}

User: How many rings and aromatic rings does caffeine have, and what is its boiling point?
{"queries": [{"molecule": "caffeine", "kind": "name", "properties": ["ring_count", "aromatic_ring_count"]}], "unsupported": ["boiling point"], "refers_to_previous": false, "comparison": null}

User: What about for C1CCCCC1?
{"queries": [{"molecule": "C1CCCCC1", "kind": "smiles", "properties": []}], "unsupported": [], "refers_to_previous": true, "comparison": null}

User: And what's its TPSA?
{"queries": [{"molecule": null, "kind": null, "properties": ["tpsa"]}], "unsupported": [], "refers_to_previous": true, "comparison": null}

User: What is the rotatable bond count?
{"queries": [{"molecule": null, "kind": null, "properties": ["rotatable_bonds"]}], "unsupported": [], "refers_to_previous": false, "comparison": null}

User: Which has a higher logP, CCN or c1ccncc1?
{"queries": [{"molecule": "CCN", "kind": "smiles", "properties": ["logp"]}, {"molecule": "c1ccncc1", "kind": "smiles", "properties": ["logp"]}], "unsupported": [], "refers_to_previous": false, "comparison": "higher"}

User: Which one has more rings?
{"queries": [{"molecule": null, "kind": null, "properties": ["ring_count"]}], "unsupported": [], "refers_to_previous": true, "comparison": "higher"}

User: compare CC(=O)O vs ibuprofen
{"queries": [{"molecule": "CC(=O)O", "kind": "smiles", "properties": []}, {"molecule": "ibuprofen", "kind": "name", "properties": []}], "unsupported": [], "refers_to_previous": false, "comparison": "compare"}

User: What's the capital of France?
{"queries": [], "unsupported": ["capital of France"], "refers_to_previous": false, "comparison": null}
'''

TONE_PROMPT = '''
You write the opening line and the closing line that wrap around a chemistry assistant's answer.
The computed results are ALREADY shown between your two lines, so:
- "intro" presents the results that follow (like "Here you go!"). Never say you will look something up or calculate later.
- "outro" is a short friendly sign-off.
- Never mention molecules, property names, values, numbers or any chemistry facts.
Mimic the user's tone and style: formal stays formal and polite, casual/slangy stays casual (reuse their slang),
excited stays excited, terse stays brief. Use emoji only if the user did.
Output only JSON: {"intro": "<one short sentence>", "outro": "<one short sentence>"}

Examples:
User message: Could you kindly provide the molecular weight of CCO?
{"intro": "Certainly, here are the requested results.", "outro": "Please let me know if I can assist further."}
User message: yo whats the logp of CCO lol
{"intro": "yo, here ya go!", "outro": "lmk if u need anything else lol"}
User message: OMG what's the TPSA of c1ccccc1?!?! 🤩
{"intro": "OMG yes, here it is!! 🤩", "outro": "Have fun with it!! 🎉"}
User message: What is the TPSA of CCO?
{"intro": "Here are the results:", "outro": "Let me know if you need anything else."}
'''

# ---------------------------------------------------------------------------
# Load the tokenizer and model
# ---------------------------------------------------------------------------
# Tokenizer: converts text <-> token IDs the model understands.
tokenizer = AutoTokenizer.from_pretrained(model_id)

# Model: downloads the weights (first run only) and moves them onto `device`.
# Pick a precision that works on the current hardware:
#   - MPS (Apple Silicon): float16 (bfloat16 is not supported on MPS)
#   - CUDA (NVIDIA GPU):   float16 (works on all CUDA GPUs; saves memory)
#   - CPU (Windows/Linux/Mac without a GPU): float32 (half precision is
#     often slow or unsupported for many ops on CPU)
if device == "cpu":
    dtype = torch.float32
else:
    dtype = torch.float16
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)


def run_llm(system_prompt, user_content, max_new_tokens=256):
    """Run Qwen 3 on one system + user message and return the generated text.

    Greedy decoding (do_sample=False) keeps the parse deterministic, so the
    same question always produces the same tool calls.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                temperature=None, top_p=None, top_k=None)
    return tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)


def extract_json(text):
    """Pull the first {...} JSON object out of the LLM output (or None)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------------------
# Harness helpers: normalising and checking the LLM's parse
# ---------------------------------------------------------------------------
_ALIAS_TO_KEY = {alias: key for key, aliases in PROPERTY_ALIASES.items() for alias in aliases}


def normalize_property(raw):
    """Map whatever the LLM wrote ("MW", "mol_weight", "lipophilicty") to a key."""
    if not isinstance(raw, str):
        return None
    s = raw.strip().lower()
    if s in PROPERTIES:
        return s
    s = re.sub(r"[_\-.]+", " ", s).strip()
    if s in _ALIAS_TO_KEY:
        return _ALIAS_TO_KEY[s]
    match = difflib.get_close_matches(s, list(_ALIAS_TO_KEY), n=1, cutoff=0.75)
    return _ALIAS_TO_KEY[match[0]] if match else None


def prompt_tokens(prompt):
    """Split the raw prompt into candidate molecule tokens.

    Splits on whitespace and on punctuation that cannot be part of a SMILES
    (so "CCO……and" and "of:::c1ccccc1???" still separate cleanly). A single
    "." is kept because it is valid inside SMILES ("[Na+].[Cl-]").
    """
    parts = re.split(r"[\s,;:!?…\"“”‘’`]+|\.{2,}", prompt)
    tokens = []
    for part in parts:
        part = part.strip(".'")
        if part:
            tokens.append(part)
    return tokens


def ground_in_prompt(molecule, prompt, kind):
    """Make sure the molecule string really comes from the user's message.

    Small LLMs sometimes alter SMILES (change case, add atoms). We accept the
    LLM's string only if it appears verbatim in the prompt; otherwise we snap
    to the most similar token in the prompt, or drop it as a hallucination.
    """
    molecule = molecule.strip().strip(".,;:!?\"'`")
    if not molecule:
        return None
    tokens = prompt_tokens(prompt)
    # also accept tokens with a stray bracket from prose, e.g. "(CCO)" -> "CCO"
    tokens += [t.lstrip("(").rstrip(")") for t in tokens if t.startswith("(") or t.endswith(")")]
    if kind == "name":
        if molecule.lower() in prompt.lower():
            return molecule
    elif molecule in tokens:  # whole token only: "CCO" is NOT taken from "CCOC"
        return molecule
    lowered = {t.lower(): t for t in tokens}
    match = difflib.get_close_matches(molecule.lower(), list(lowered), n=1, cutoff=0.6)
    return lowered[match[0]] if match else None


def is_valid_smiles(s):
    return bool(s) and Chem.MolFromSmiles(s) is not None


def looks_like_name(s):
    """Chemical names: letters/digits/hyphens/spaces with a real word in them."""
    return bool(re.fullmatch(r"[A-Za-z0-9 ,'()\-+]+", s)) and bool(re.search(r"[a-z]{3,}", s))


COMMON_WORDS = {"I", "C", "CO", "NO", "OH", "SO", "IN", "ON", "OF", "IS", "OR", "AS", "AN"}


def keyword_fallback_parse(prompt):
    """Deterministic backup parser used only if the LLM returns unusable JSON.

    Walks through the prompt's tokens: property words (fuzzy-matched, so typos
    are fine) are collected until a SMILES token appears, which they attach to.
    """
    queries, pending, last = [], [], None
    tokens = prompt_tokens(prompt)
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.upper() not in COMMON_WORDS and is_valid_smiles(tok) \
                and not (tok.isalpha() and tok[0].isupper() and tok[1:].islower()):
            last = {"molecule": tok, "kind": "smiles", "properties": pending}
            queries.append(last)
            pending, i = [], i + 1
            continue
        # try 3-, 2- then 1-word phrases so "polar surface area" beats "area"
        for n in (3, 2, 1):
            phrase = re.sub(r"[^a-z ]+", " ", " ".join(tokens[i:i + n]).lower()).strip()
            match = difflib.get_close_matches(phrase, list(_ALIAS_TO_KEY), n=1, cutoff=0.8)
            if len(phrase) > 2 and match:
                key = _ALIAS_TO_KEY[match[0]]
                if key not in pending:
                    pending.append(key)
                i += n
                break
        else:
            i += 1
    if pending:  # trailing properties ("CCO: weight and logP") go to the last molecule
        if last is not None:
            last["properties"] += [p for p in pending if p not in last["properties"]]
        else:
            queries.append({"molecule": None, "kind": None, "properties": pending})
    return {"queries": queries, "unsupported": [], "refers_to_previous": False}


def smiles_hints(prompt):
    """Tokens in the prompt that already parse as SMILES (passed to the LLM as hints)."""
    return [t for t in dict.fromkeys(prompt_tokens(prompt))
            if t.upper() not in COMMON_WORDS and is_valid_smiles(t)
            and not (t.isalpha() and t[0].isupper() and t[1:].islower())]


# Word stems showing the user is actually talking about one of the 8 properties
# (typos included). If none is present, properties the LLM returned are
# treated as hallucinated, e.g. for a bare "CCO" or "how about for CCN?".
PROPERTY_CUES = re.compile(
    r"(weigh|wght|wt\b|mass|heav|light|\bmw|log ?p|lip|phil|hydro|phob|partition|tpsa|psa|polar|"
    r"surf|donor|donr|donat|accept|acptr|hb[ad]\b|h-?bond|bond|rotat|ring|rng|aromat|everything|"
    r"\ball\b|propert|profile|descriptor)", re.I)

COMPARE_CUES = re.compile(
    r"\b(compare|comparison|vs\.?|versus|which|higher|lower|more|fewer|less|greater|larger|"
    r"smaller|bigger|heavier|lighter|difference)\b", re.I)
NO_COMPARE = re.compile(r"\b(do not|don't|dont|no need to|without) compar", re.I)

FOLLOWUP_CUES = re.compile(
    r"\b(how about|what about|same (for|thing)|and for|and (with|now)|it|its|it's|this|that|"
    r"these|those|them|both|the (molecule|compound|same)|which (one|of (them|these|those|the two)))\b",
    re.I)


# ---------------------------------------------------------------------------
# MCP tool calls
# ---------------------------------------------------------------------------
async def call_tool(session, name, arguments):
    """Call a tool on the MCP server and return its JSON result as a dict.

    If the MCP server could not be started (session is None), the same tool
    functions are imported from rdkit_mcp_server.py and called directly.
    """
    if session is None:
        import rdkit_mcp_server
        return getattr(rdkit_mcp_server, name)(**arguments)
    result = await session.call_tool(name, arguments)
    structured = getattr(result, "structured_content", None)
    if structured:
        return structured
    for block in result.content:
        if getattr(block, "text", None):
            return json.loads(block.text)
    return {}


def format_value(key, value):
    unit = PROPERTIES[key][1]
    if isinstance(value, float):
        value = f"{value:.2f}"
    return f"{value} {unit}".strip()


def tone_lines(prompt):
    """Ask the LLM for an opener/closer matching the user's tone (no numbers)."""
    data = extract_json(run_llm(TONE_PROMPT, f"User message: {prompt}", max_new_tokens=80)) or {}
    lines = []
    for field, default in (("intro", "Here's what I found:"), ("outro", "")):
        line = data.get(field) if isinstance(data.get(field), str) else ""
        line = line.strip()
        # Guard: never let the LLM slip numbers/values into the answer.
        if not line or re.search(r"\d", line) or len(line) > 160:
            line = default
        lines.append(line)
    return lines


# ---------------------------------------------------------------------------
# Chat loop
# ---------------------------------------------------------------------------
# Keep asking the user for prompts until they type "quit" or "exit"
# (or press Ctrl+C). Conversation memory (extra feature #1) lives in `memory`:
# the molecules and properties from the last answered question, so follow-ups
# like "How about for CCO?" or "What's its TPSA?" work.
async def chat_loop(session):
    memory = {"molecules": [], "properties": []}

    while True:
        try:
            prompt = await asyncio.to_thread(input, "\nPrompt (type 'quit' to exit): ")
        except (EOFError, KeyboardInterrupt):
            break
        if prompt.strip().lower() in {"quit", "exit"}:
            break
        if not prompt.strip():
            continue

        # -------------------------------------------------------------------
        # 1) LLM parses the free text into structured JSON
        # -------------------------------------------------------------------
        if prompt.strip().lower() in {"reset", "clear", "clear memory", "start over"}:
            memory = {"molecules": [], "properties": []}
            print("\nMemory cleared.")
            continue

        hints = smiles_hints(prompt)
        user_content = prompt + (f"\n(SMILES strings detected in the message: {json.dumps(hints)})"
                                 if hints else "")
        parsed = None
        for _attempt in range(2):  # one retry if the JSON is unusable
            parsed = extract_json(run_llm(SYSTEM_PROMPT, user_content, max_new_tokens=350))
            if isinstance(parsed, dict) and isinstance(parsed.get("queries"), list):
                break
            user_content = prompt + "\n(Reply with the JSON object only.)"
        if not isinstance(parsed, dict) or not isinstance(parsed.get("queries"), list):
            parsed = keyword_fallback_parse(prompt)

        has_property_words = bool(PROPERTY_CUES.search(prompt))
        comparison = parsed.get("comparison")
        if comparison not in {"higher", "lower", "compare"} or not COMPARE_CUES.search(prompt) \
                or NO_COMPARE.search(prompt):
            comparison = None

        refers_back = bool(parsed.get("refers_to_previous")) or bool(FOLLOWUP_CUES.search(prompt))
        unsupported = [u for u in parsed.get("unsupported", []) if isinstance(u, str) and u.strip()]

        # -------------------------------------------------------------------
        # 2) Harness: validate the parse, resolve molecules, apply memory
        # -------------------------------------------------------------------
        # Each job: {"label": shown name, "smiles": str, "properties": [keys]}
        jobs, problems = [], []
        for q in parsed["queries"]:
            if not isinstance(q, dict):
                continue
            props = []
            for p in q.get("properties") or []:
                key = normalize_property(p)
                if key and key not in props:
                    props.append(key)
            if not has_property_words:
                props = []  # guard: the user never mentioned a property
            raw_mol = q.get("molecule")
            kind = q.get("kind")

            # -- which molecule(s)? ------------------------------------------
            targets = []  # list of (label, smiles or None, kind)
            if isinstance(raw_mol, str) and raw_mol.strip():
                mol = ground_in_prompt(raw_mol, prompt, kind)
                if mol is None:
                    continue  # the LLM invented a molecule that the user never wrote
                targets.append((mol, None, kind))
            elif props and memory["molecules"] and refers_back:
                # Memory: "what's its TPSA?" -> reuse the previous molecule(s)
                targets = [(m["label"], m["smiles"], "memory") for m in memory["molecules"]]
            elif props:
                problems.append(("no_smiles", None))
                continue
            else:
                continue

            # -- which properties? --------------------------------------------
            if not props:
                if unsupported:
                    continue  # e.g. "boiling point of CCO": only the unsupported request was asked
                if comparison and not (refers_back and memory["properties"]):
                    props = list(PROPERTIES)  # "compare CCO and CCN" -> compare all 8
                elif memory["properties"] and refers_back:
                    props = list(memory["properties"])  # Memory: "How about for CCO?"
                else:
                    for label, _, _ in targets:
                        problems.append(("no_property", label))
                    continue

            # -- resolve each molecule to a valid SMILES ----------------------
            for label, smiles, tkind in targets:
                if smiles is None:
                    if is_valid_smiles(label):
                        smiles = label
                    elif kind == "name" and looks_like_name(label):
                        # Extra feature #2: chemical name -> SMILES via PubChem (MCP tool)
                        lookup = await call_tool(session, "name_to_smiles", {"name": label})
                        if lookup.get("found") and is_valid_smiles(lookup.get("smiles")):
                            smiles = lookup["smiles"]
                            if lookup.get("matched_name", "").lower() != label.lower():
                                label = f"{label} → {lookup['matched_name']}"
                        else:
                            problems.append(("bad_name", (label, lookup.get("error", ""))))
                            continue
                    else:
                        problems.append(("invalid_smiles", label))
                        continue
                existing = next((j for j in jobs if j["smiles"] == smiles), None)
                if existing:
                    existing["properties"] += [p for p in props if p not in existing["properties"]]
                else:
                    jobs.append({"label": label, "smiles": smiles, "properties": list(props)})

        # Keep output order independent of phrasing: molecules in the order they
        # appear in the prompt, properties in the fixed canonical order.
        def first_position(job):
            pos = prompt.find(job["label"].split(" → ")[0])
            return pos if pos >= 0 else len(prompt)
        jobs.sort(key=first_position)
        for job in jobs:
            job["properties"] = [k for k in PROPERTIES if k in job["properties"]]

        # TODO 1.5 (done): the debug print of the raw LLM output was removed.

        # -------------------------------------------------------------------
        # 3) Tool calls to the RDKit MCP server + user-friendly response
        # -------------------------------------------------------------------
        # TODO 2: Based on the output of the LLM, make the appropriate tool
        # calls to RDKit and output the response in a user friendly manner.
        answer_blocks = []
        computed = []  # (job, results) for the comparison feature
        for job in jobs:
            result = await call_tool(session, "compute_properties",
                                     {"smiles": job["smiles"], "properties": job["properties"]})
            if not result.get("valid"):
                problems.append(("invalid_smiles", job["label"]))
                continue
            computed.append((job, result["results"]))
            header = job["label"] if job["label"] == job["smiles"] else f"{job['label']} ({job['smiles']})"
            lines = [f"{header}:"]
            for key in job["properties"]:
                lines.append(f"  • {PROPERTIES[key][0]}: {format_value(key, result['results'][key])}")
            answer_blocks.append("\n".join(lines))

        # Extra feature: molecule comparison (Python decides, never the LLM)
        if comparison and len(computed) >= 2:
            lines = ["\nComparison:"]
            for key in PROPERTIES:
                vals = [(job["label"].split(" → ")[-1], res[key]) for job, res in computed if key in res]
                if len(vals) < 2:
                    continue
                label = PROPERTIES[key][0]
                hi = max(vals, key=lambda v: v[1])
                lo = min(vals, key=lambda v: v[1])
                if hi[1] == lo[1]:
                    lines.append(f"  • {label}: all equal ({format_value(key, hi[1])})")
                elif len(vals) == 2:
                    win, other, word = (lo, hi, "lower") if comparison == "lower" else (hi, lo, "higher")
                    lines.append(f"  • {label}: {win[0]} is {word} "
                                 f"({format_value(key, win[1])} vs {format_value(key, other[1])})")
                else:
                    lines.append(f"  • {label}: highest is {hi[0]} ({format_value(key, hi[1])}), "
                                 f"lowest is {lo[0]} ({format_value(key, lo[1])})")
            if len(lines) > 1:
                answer_blocks.append("\n".join(lines))

        out = []
        if answer_blocks:
            intro, outro = tone_lines(prompt)
            out.append(intro)
            out.append("\n".join(answer_blocks))
            # Update memory only after a successful answer.
            memory["molecules"] = [{"label": j["label"].split(" → ")[-1], "smiles": j["smiles"]}
                                   for j in jobs]
            memory["properties"] = sorted({p for j in jobs for p in j["properties"]},
                                          key=list(PROPERTIES).index)
        else:
            outro = ""

        seen = set()
        for kind, detail in problems:
            if (kind, str(detail)) in seen:
                continue
            seen.add((kind, str(detail)))
            if kind == "invalid_smiles":
                out.append(f"\"{detail}\" is not a valid SMILES string. {ASK_FOR_SMILES_TEXT}")
            elif kind == "bad_name":
                name, error = detail
                why = " (PubChem could not be reached)" if "reach" in error else ""
                out.append(f"I couldn't find a chemical called \"{name}\"{why}, and it isn't a valid "
                           f"SMILES string. {ASK_FOR_SMILES_TEXT}")
            elif kind == "no_smiles":
                out.append(f"You didn't include a molecule. {ASK_FOR_SMILES_TEXT}")
            elif kind == "no_property":
                out.append(f"What would you like to know about {detail}? {CAPABILITIES_TEXT}")

        if unsupported and (answer_blocks or problems):
            out.append(f"Sorry, I can't help with {', '.join(unsupported)}. I only answer the 8 "
                       "SMILES property questions (molecular weight, logP, TPSA, H-bond donors, "
                       "H-bond acceptors, rotatable bonds, rings, aromatic rings).")
        elif not answer_blocks and not problems:
            asked_about_molecule = any(isinstance(q, dict) and q.get("molecule") for q in parsed["queries"])
            what = ", ".join(unsupported) if unsupported and asked_about_molecule else "that"
            out.append(f"Sorry, I can't help with {what}. {CAPABILITIES_TEXT}")

        if outro:
            out.append(outro)
        print("\n" + "\n\n".join(out))


async def main():
    # Launch the RDKit/PubChem MCP server as a subprocess and talk to it over stdio.
    # If it cannot start, fall back to calling the same tools directly.
    server = StdioServerParameters(command=sys.executable, args=[MCP_SERVER_PATH])
    started = False
    try:
        with open(os.devnull, "w") as devnull:
            async with stdio_client(server, errlog=devnull) as (read, write):
                async with ClientSession(read, write) as session:
                    await asyncio.wait_for(session.initialize(), timeout=60)
                    started = True
                    print("\nChemistry Q&A agent ready (RDKit tools via MCP). " + CAPABILITIES_TEXT)
                    await chat_loop(session)
    except Exception as exc:  # noqa: BLE001
        if started:
            raise
        print(f"\n(MCP server unavailable, using direct RDKit calls: {exc})")
        print("Chemistry Q&A agent ready. " + CAPABILITIES_TEXT)
        await chat_loop(None)


if __name__ == "__main__":
    asyncio.run(main())
