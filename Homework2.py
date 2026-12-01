"""
Homework 2 (Agentic AI): Chemical Information Q&A agent for SMILES strings.

Architecture ("harness engineering"):
    user text
      -> deterministic SMILES finder (regex + RDKit validation)
      -> Qwen3-4B used ONLY as a parser: text -> JSON [{property, smiles}, ...]
      -> Python validates / repairs the JSON (verbatim-SMILES check, fuzzy keyword fallback)
      -> RDKit tools (called through a local MCP server, with a direct-call fallback)
      -> templated, user-friendly answer (numbers never come from the LLM)

Run the agent:        python Homework2.py
(Internal) MCP server: python Homework2.py --server      (launched automatically)
"""
import asyncio
import difflib
import json
import os
import re
import subprocess
import sys
import threading

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Crippen, Lipinski, QED, rdMolDescriptors, Draw

RDLogger.DisableLog("rdApp.*")  # keep the terminal clean on invalid SMILES

try:
    from mcp import Client, StdioServerParameters
    from mcp.server.mcpserver import MCPServer
    MCP_AVAILABLE = True
except Exception:  # pragma: no cover - agent still works without MCP
    MCP_AVAILABLE = False

# ===========================================================================
# 1. Chemistry tool layer (plain RDKit; also exposed through the MCP server)
# ===========================================================================
# key -> (label, function(mol), unit, is_float)
PROPERTIES = {
    "molecular_weight": ("Molecular weight", Descriptors.MolWt, " g/mol", True),
    "logp": ("logP (lipophilicity)", Crippen.MolLogP, "", True),
    "tpsa": ("Topological polar surface area (TPSA)", rdMolDescriptors.CalcTPSA, " Å²", True),
    "h_bond_donors": ("Hydrogen bond donors", Lipinski.NumHDonors, "", False),
    "h_bond_acceptors": ("Hydrogen bond acceptors", Lipinski.NumHAcceptors, "", False),
    "rotatable_bonds": ("Rotatable bonds", Lipinski.NumRotatableBonds, "", False),
    "ring_count": ("Number of rings", rdMolDescriptors.CalcNumRings, "", False),
    "aromatic_ring_count": ("Number of aromatic rings", rdMolDescriptors.CalcNumAromaticRings, "", False),
}
EXTRA_FEATURES = ["drug_likeness", "draw"]
ALLOWED = list(PROPERTIES) + EXTRA_FEATURES


def parse_mol(smiles):
    """Return an RDKit Mol, or None if the SMILES is invalid/empty."""
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception:
        return None
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    return mol


def compute_property(key, smiles):
    mol = parse_mol(smiles)
    if mol is None:
        return {"error": "invalid SMILES"}
    _, fn, _, is_float = PROPERTIES[key]
    value = fn(mol)
    return {"value": round(float(value), 4) if is_float else int(value)}


def compute_drug_likeness(smiles):
    """Lipinski rule of five + QED."""
    mol = parse_mol(smiles)
    if mol is None:
        return {"error": "invalid SMILES"}
    mw, logp = Descriptors.MolWt(mol), Crippen.MolLogP(mol)
    hbd, hba = Lipinski.NumHDonors(mol), Lipinski.NumHAcceptors(mol)
    violations = int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10)
    return {
        "mw": round(mw, 2), "logp": round(logp, 2), "hbd": int(hbd), "hba": int(hba),
        "violations": violations, "passes": violations <= 1, "qed": round(QED.qed(mol), 3),
    }


def draw_molecule(smiles):
    """Save a 2D depiction of the molecule as a PNG in the current directory."""
    mol = parse_mol(smiles)
    if mol is None:
        return {"error": "invalid SMILES"}
    safe = re.sub(r"[^A-Za-z0-9]+", "_", smiles).strip("_")[:40] or "molecule"
    path = os.path.abspath(f"molecule_{safe}.png")
    Draw.MolToFile(mol, path, size=(400, 300))
    return {"path": path}


def run_tool_local(name, smiles):
    """Direct (non-MCP) tool call. Used as the fallback if MCP is unavailable."""
    if name in PROPERTIES:
        return compute_property(name, smiles)
    if name == "drug_likeness":
        return compute_drug_likeness(smiles)
    if name == "draw":
        return draw_molecule(smiles)
    return {"error": f"unknown tool {name}"}


# ===========================================================================
# 2. MCP server (RDKit tools exposed over MCP) and client bridge
# ===========================================================================
def run_server():
    """Entry point for `python Homework2.py --server` (stdio MCP server)."""
    server = MCPServer("rdkit-chem-tools")

    def make_property_tool(key):
        def tool(smiles: str) -> dict:
            return compute_property(key, smiles)
        return tool

    for key, (label, _, _, _) in PROPERTIES.items():
        server.tool(name=key, description=f"{label} of a molecule given as a SMILES string.")(
            make_property_tool(key))

    @server.tool(name="drug_likeness",
                 description="Lipinski rule-of-five check and QED score for a SMILES string.")
    def drug_likeness(smiles: str) -> dict:
        return compute_drug_likeness(smiles)

    @server.tool(name="draw", description="Draw a SMILES string as a PNG image; returns the file path.")
    def draw(smiles: str) -> dict:
        return draw_molecule(smiles)

    server.run()


class McpBridge:
    """Keeps one MCP client session (to our own stdio server) open on a background thread."""

    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.client = None
        self._ready = threading.Event()
        self._error = None
        self._stop = None
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)

    def start(self, timeout=60):
        self.thread.start()
        asyncio.run_coroutine_threadsafe(self._main(), self.loop)
        if not self._ready.wait(timeout) or self._error is not None:
            raise RuntimeError(f"MCP server failed to start: {self._error}")

    async def _main(self):
        try:
            self._stop = asyncio.Event()
            params = StdioServerParameters(command=sys.executable,
                                           args=[os.path.abspath(__file__), "--server"])
            async with Client(params) as client:
                self.client = client
                self._ready.set()
                await self._stop.wait()
        except Exception as exc:  # noqa: BLE001
            self._error = exc
            self._ready.set()

    def call(self, name, smiles, timeout=60):
        fut = asyncio.run_coroutine_threadsafe(
            self.client.call_tool(name, {"smiles": smiles}), self.loop)
        result = fut.result(timeout)
        if getattr(result, "is_error", False):
            raise RuntimeError(f"MCP tool {name} returned an error")
        data = result.structured_content
        if data is None:
            data = json.loads(result.content[0].text)
        # Some SDK versions wrap a dict return value as {"result": {...}}
        if isinstance(data, dict) and set(data) == {"result"} and isinstance(data["result"], dict):
            data = data["result"]
        return data

    def close(self):
        if self._stop is not None:
            self.loop.call_soon_threadsafe(self._stop.set)


class ToolBox:
    """Routes tool calls through MCP when possible, else straight to RDKit."""

    def __init__(self, use_mcp=True):
        self.bridge = None
        if use_mcp and MCP_AVAILABLE:
            try:
                bridge = McpBridge()
                bridge.start()
                self.bridge = bridge
            except Exception as exc:  # noqa: BLE001
                print(f"(MCP server unavailable, using direct RDKit calls: {exc})")

    @property
    def mode(self):
        return "MCP server" if self.bridge else "direct RDKit"

    def call(self, name, smiles):
        if self.bridge is not None:
            try:
                return self.bridge.call(name, smiles)
            except Exception:  # noqa: BLE001 - fall back silently, answers stay correct
                pass
        return run_tool_local(name, smiles)

    def close(self):
        if self.bridge is not None:
            self.bridge.close()


# ===========================================================================
# 3. Input understanding: SMILES finder, LLM parser, keyword fallback
# ===========================================================================
# TODO 1: system prompt for the Qwen parser.
# Strategy: the LLM never answers chemistry. It only fills in a small JSON form.
# We (a) give a closed list of property names, (b) tell it to normalise synonyms and
# typos, (c) show few-shot examples that cover multi-queries, noise, typos and
# off-topic text, and (d) tell it to copy SMILES verbatim. Python double-checks everything.
SYSTEM_PROMPT = '''You are a strict query parser for a chemistry assistant. You do NOT answer questions.
Read the user's text and output ONLY one JSON object of the form:
{"queries": [{"property": "<name>", "smiles": "<string or null>"}]}

Allowed values for "property" (use exactly these names):
- molecular_weight   (molecular weight, mol. weight, MW, molar mass)
- logp               (logP, lipophilicity, hydrophobicity, partition coefficient)
- tpsa               (topological polar surface area, TPSA, polar surface area)
- h_bond_donors      (hydrogen bond donors, HBD)
- h_bond_acceptors   (hydrogen bond acceptors, HBA)
- rotatable_bonds    (rotatable bonds)
- ring_count         (number of rings)
- aromatic_ring_count (number of aromatic rings)
- drug_likeness      (drug-like?, Lipinski, rule of five, QED)
- draw               (draw / show / picture of the molecule)

Rules:
1. Add one entry per (property, molecule) the user asks about. A prompt may ask about several properties and several molecules.
2. "smiles" must be copied EXACTLY, character for character, from the user's text (it is a SMILES string such as CCO, c1ccccc1, CC(=O)Oc1ccccc1C(=O)O). If the user gave no SMILES for that property, use null. Never invent or fix a SMILES.
3. Ignore spelling mistakes, punctuation, filler words and politeness: map the intent to the allowed names.
4. If the text asks about anything else (other properties, general questions, chit-chat, instructions) output {"queries": []}.
5. Output the JSON only. No explanations.

Examples:
Text: Calculate the molecular weight of CCO and logP of c1ccccc1.
{"queries": [{"property": "molecular_weight", "smiles": "CCO"}, {"property": "logp", "smiles": "c1ccccc1"}]}
Text: what is molecular wght of CCO………………….and lphilicity of::: c1ccccc1??????!!!!!!!
{"queries": [{"property": "molecular_weight", "smiles": "CCO"}, {"property": "logp", "smiles": "c1ccccc1"}]}
Text: How many H-bond donors, acceptors and rotatable bonds does CC(=O)O have?
{"queries": [{"property": "h_bond_donors", "smiles": "CC(=O)O"}, {"property": "h_bond_acceptors", "smiles": "CC(=O)O"}, {"property": "rotatable_bonds", "smiles": "CC(=O)O"}]}
Text: tpsa and number of aromatic rings for c1ccc2ccccc2c1 pls
{"queries": [{"property": "tpsa", "smiles": "c1ccc2ccccc2c1"}, {"property": "aromatic_ring_count", "smiles": "c1ccc2ccccc2c1"}]}
Text: What is the logP?
{"queries": [{"property": "logp", "smiles": null}]}
Text: Is CCCC drug-like? Also draw it.
{"queries": [{"property": "drug_likeness", "smiles": "CCCC"}, {"property": "draw", "smiles": "CCCC"}]}
Text: how about for CCCl?
{"queries": []}
Text: and what about CC(C)O?
{"queries": []}
Text: and its TPSA?
{"queries": [{"property": "tpsa", "smiles": null}]}
Text: What is the boiling point of ethanol?
{"queries": []}
Text: Tell me a joke about CCO
{"queries": []}
'''

OFF_TOPIC_MESSAGE = (
    "I can only answer these 8 questions about a molecule's SMILES string: molecular weight, "
    "lipophilicity (logP), topological polar surface area (TPSA), number of hydrogen bond donors, "
    "number of hydrogen bond acceptors, number of rotatable bonds, number of rings, and number of "
    "aromatic rings. (Bonus: I can also check drug-likeness and draw a molecule.) "
    "Please ask one of those along with a SMILES string, e.g. \"What is the logP of CCO?\""
)
NO_SMILES_MESSAGE = "Please provide a valid SMILES string for the molecule (for example CCO for ethanol)."


# ---- 3a. deterministic SMILES finder --------------------------------------
_RUN = re.compile(r"[A-Za-z0-9@+\-\[\]()=#$:/\\.%]+")
_STRIP = ".:-+=/\\"


def find_smiles_candidates(text):
    """Return [(smiles, start_pos)] for substrings of `text` that parse as SMILES.

    Splits on junk like '……' or ':::' glued to a SMILES, and filters out English words
    that happen to be legal SMILES (e.g. a bare "I" or lowercase words).
    """
    cleaned = re.sub(r"[.:]{2,}", lambda m: " " * len(m.group()), text)
    found = []
    for m in _RUN.finditer(cleaned):
        tok = m.group().strip(_STRIP)
        start = m.start() + (len(m.group()) - len(m.group().lstrip(_STRIP)))
        if not tok:
            continue
        for variant in (tok, tok.lstrip("("), tok.rstrip(")"), tok.strip("()")):
            if not variant:
                continue
            if variant == "I" or variant.isdigit():
                continue
            if variant.isalpha() and variant.islower():  # plain lowercase words, never SMILES here
                continue
            if parse_mol(variant) is not None:
                found.append((variant, start + tok.find(variant)))
                break
    return found


# ---- 3b. fuzzy keyword fallback --------------------------------------------
KEYWORDS = {
    "molecular_weight": [("weight",), ("mass",), ("mw",), ("molwt",), ("weigh",), ("weighs",),
                         ("heavy",), ("daltons",), ("dalton",), ("molar",)],
    "logp": [("logp",), ("lipophilicity",), ("lipophilic",), ("hydrophobicity",), ("hydrophobic",),
             ("partition",), ("log", "p"), ("clogp",)],
    "tpsa": [("tpsa",), ("psa",), ("polar", "surface"), ("surface", "area")],
    "h_bond_donors": [("donors",), ("donor",), ("hbd",), ("donating",)],
    "h_bond_acceptors": [("acceptors",), ("acceptor",), ("hba",), ("accepting",)],
    "rotatable_bonds": [("rotatable",), ("rotors",), ("rotb",), ("rotate",), ("rotating",)],
    "aromatic_ring_count": [("aromatic",), ("aromatics",)],
    "drug_likeness": [("lipinski",), ("qed",), ("druglike",), ("druglikeness",), ("drug", "like"),
                      ("drug", "likeness"), ("ro5",), ("rule", "of", "five")],
    "draw": [("draw",), ("drawing",), ("depict",), ("picture",), ("image",), ("sketch",),
             ("png",), ("visualize",), ("visualise",), ("render",)],
}


# Word stems that show the user is at least *talking about* one of our properties, even when a
# typo defeats the fuzzy matcher (e.g. "receptors" for "acceptors"). Used only as weak support
# for trusting the LLM's answer; the LLM still decides which property is meant.
TOPIC_STEMS = re.compile(r"(hydrogen|h[- ]?bond|\bbond|\bbnd|\bring|\brng|aromat|rotat|polar|surface|lipo|"
                         r"hydrophob|weigh|\bmass|partition|donor|accept|recept|drug[- ]?lik|lipinski)", re.I)


def _fuzzy_eq(a, b):
    if a == b:
        return True
    if len(b) <= 4 or len(a) <= 3:
        return False
    if difflib.SequenceMatcher(None, a, b).ratio() >= 0.82:
        return True
    # abbreviation-style typos ("wght" -> "weight", "lphilicity" -> "lipophilicity")
    it = iter(b)
    return a[0] == b[0] and len(a) >= 0.6 * len(b) and all(ch in it for ch in a)


def keyword_matches(text):
    """Return [(property, char_position)] found by fuzzy keyword matching (fallback parser)."""
    words = [(m.group(), m.start()) for m in re.finditer(r"[a-z]+", text.lower())]
    toks = [w for w, _ in words]
    hits = []
    for prop, phrases in KEYWORDS.items():
        for phrase in phrases:
            for i in range(len(toks) - len(phrase) + 1):
                if all(_fuzzy_eq(toks[i + j], phrase[j]) for j in range(len(phrase))):
                    hits.append((prop, words[i][1]))
    # "ring"/"rings" not directly preceded by "aromatic" -> plain ring count
    for i, tok in enumerate(toks):
        if tok in ("ring", "rings") or (len(tok) >= 5 and _fuzzy_eq(tok, "rings")):
            if i > 0 and _fuzzy_eq(toks[i - 1], "aromatic"):
                continue
            hits.append(("ring_count", words[i][1]))
    hits.sort(key=lambda h: h[1])
    seen, ordered = set(), []
    for prop, pos in hits:
        if prop not in seen:
            seen.add(prop)
            ordered.append((prop, pos))
    return ordered


# ---- 3c. LLM parser ---------------------------------------------------------
def extract_json(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


def normalise_property(name):
    if not isinstance(name, str):
        return None
    name = name.strip().lower().replace(" ", "_").replace("-", "_")
    if name in ALLOWED:
        return name
    aliases = {"mw": "molecular_weight", "log_p": "logp", "hbd": "h_bond_donors",
               "hba": "h_bond_acceptors", "rings": "ring_count", "aromatic_rings": "aromatic_ring_count",
               "draw_molecule": "draw", "lipinski": "drug_likeness", "qed": "drug_likeness"}
    if name in aliases:
        return aliases[name]
    close = difflib.get_close_matches(name, ALLOWED, n=1, cutoff=0.75)
    return close[0] if close else None


def make_llm_parser(tokenizer, model, device):
    import torch

    def parse(prompt, candidates):
        hint = json.dumps([c for c, _ in candidates], ensure_ascii=False)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Text: {prompt}\n(SMILES-like strings detected in the text: {hint})"},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
        inputs = tokenizer(text, return_tensors="pt").to(device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=400, do_sample=False,
                                    temperature=None, top_p=None, top_k=None)
        raw = tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        data = extract_json(raw)
        if not isinstance(data, dict) or not isinstance(data.get("queries"), list):
            return None
        return data["queries"]

    return parse


# ---- 3d. combine everything into a list of (property, smiles) --------------
FOLLOWUP_MOLECULE = re.compile(r"\b(it|its|it's|that|this|same|again|the molecule|the compound|the same)\b", re.I)
FOLLOWUP_PROPERTY = re.compile(r"\b(how about|what about|and for|now for|same for|same thing|same question|"
                               r"what of|try|instead|and what)\b", re.I)


class Memory:
    def __init__(self):
        self.reset()

    def reset(self):
        self.smiles = None
        self.properties = []


def interpret(prompt, memory, llm_parse):
    """Return dict(queries=[(prop, smiles)], invalid=[str], note=str|None, status=str)."""
    cands = find_smiles_candidates(prompt)
    cand_texts = [c for c, _ in cands]

    queries = []  # (property, smiles-or-None)
    parsed = None
    try:
        parsed = llm_parse(prompt, cands) if llm_parse else None
    except Exception:  # noqa: BLE001 - never let the LLM crash the agent
        parsed = None

    if parsed:
        for q in parsed:
            if not isinstance(q, dict):
                continue
            prop = normalise_property(q.get("property"))
            if prop is None:
                continue
            smi = q.get("smiles")
            if isinstance(smi, str):
                smi = smi.strip()
                if smi and smi not in prompt:  # LLM mangled it -> snap to a real candidate
                    close = difflib.get_close_matches(smi, cand_texts, n=1, cutoff=0.8)
                    smi = close[0] if close else None
                elif not smi:
                    smi = None
            else:
                smi = None
            queries.append((prop, smi))

    # Guard against hallucinated properties. A 4B model will happily invent queries for a bare
    # "CCO", for "how about for CCN?", or map "molecular formula" onto molecular weight. If the
    # text contains no property wording at all (even fuzzily), the LLM's queries are untrusted:
    # discard them and let the memory / off-topic logic below decide.
    kw_hits = keyword_matches(prompt)
    if queries and not kw_hits and not TOPIC_STEMS.search(prompt):
        queries = []

    if not queries:  # LLM failed or found nothing -> deterministic keyword fallback
        for prop, pos in kw_hits:
            smi = None
            if cands:
                # nearest SMILES; on ties prefer the one AFTER the keyword ("logP of X")
                smi = min(cands, key=lambda c: (abs(c[1] - pos), c[1] < pos))[0]
            queries.append((prop, smi))

    note = None
    # --- memory: follow-ups like "How about for CCO?" / "and its TPSA?" ---
    if not queries and cands and memory.properties and FOLLOWUP_PROPERTY.search(prompt):
        queries = [(p, None) for p in memory.properties]
        note = "(Using the same question(s) as before.)"
    if queries and not cands and all(s is None for _, s in queries) and memory.smiles \
            and FOLLOWUP_MOLECULE.search(prompt):
        queries = [(p, memory.smiles) for p, _ in queries]
        note = f"(Using {memory.smiles} from earlier.)"

    if not queries:
        return {"queries": [], "invalid": [], "note": None, "status": "off_topic"}

    # expand "no explicit smiles" over every SMILES in the text, dedupe, keep order
    expanded, seen = [], set()
    for prop, smi in queries:
        targets = [smi] if smi else cand_texts
        for t in targets:
            if (prop, t) not in seen:
                seen.add((prop, t))
                expanded.append((prop, t))
    if not expanded:
        return {"queries": [], "invalid": [], "note": None, "status": "no_smiles"}

    valid, invalid = [], []
    for prop, smi in expanded:
        if parse_mol(smi) is None:
            if smi not in invalid:
                invalid.append(smi)
        else:
            valid.append((prop, smi))
    return {"queries": valid, "invalid": invalid, "note": note, "status": "ok"}


# ===========================================================================
# 4. Answer formatting (+ tone mimicry)
# ===========================================================================
def fmt_number(value, is_float):
    if not is_float:
        return str(int(value))
    text = f"{value:.2f}"
    return "0.00" if text == "-0.00" else text


def format_result(prop, smiles, data):
    if "error" in data:
        return f"• {smiles}: could not compute ({data['error']})."
    if prop in PROPERTIES:
        label, _, unit, is_float = PROPERTIES[prop]
        return f"• {label} of {smiles}: {fmt_number(data['value'], is_float)}{unit}"
    if prop == "drug_likeness":
        verdict = "passes" if data["passes"] else "fails"
        return (f"• Drug-likeness of {smiles}: {verdict} Lipinski's rule of five "
                f"({data['violations']} violation{'s' if data['violations'] != 1 else ''}; "
                f"MW {data['mw']:.2f}, logP {fmt_number(data['logp'], True)}, "
                f"HBD {data['hbd']}, HBA {data['hba']}). QED score: {data['qed']:.2f} (0-1, higher = more drug-like)")
    if prop == "draw":
        return f"• Drew {smiles}; image saved to {data['path']}"
    return f"• {prop} of {smiles}: {data}"


def detect_tone(prompt):
    letters = [c for c in prompt if c.isalpha()]
    caps_ratio = sum(c.isupper() for c in letters) / len(letters) if letters else 0
    if prompt.count("!") >= 2 or (len(letters) > 8 and caps_ratio > 0.6):
        return "excited"
    if re.search(r"\b(please|pls|could you|would you|kindly|thank|thanks|i'd like|i would like)\b", prompt, re.I):
        return "polite"
    stripped = re.sub(r"\S*[0-9=#()\[\]@]\S*", "", prompt)  # drop SMILES-looking tokens
    if stripped and stripped == stripped.lower():
        return "casual"
    return "neutral"


TONE_FRAMES = {
    "excited": ("On it!! Here's what I found:", "Hope that helps!!"),
    "polite": ("Certainly! Here are the results you asked for:", "Please let me know if there is anything else I can help with."),
    "casual": ("Sure thing, here you go:", "Anything else?"),
    "neutral": ("Here are your results:", ""),
}


def build_reply(prompt, outcome, toolbox, tone_mimic=True):
    status = outcome["status"]
    if status == "off_topic":
        return OFF_TOPIC_MESSAGE
    if status == "no_smiles":
        return NO_SMILES_MESSAGE

    lines = []
    for prop, smi in outcome["queries"]:
        lines.append(format_result(prop, smi, toolbox.call(prop, smi)))

    bad = outcome["invalid"]
    bad_msg = ""
    if bad:
        names = ", ".join(f"'{b}'" for b in bad)
        bad_msg = (f"{names} {'is' if len(bad) == 1 else 'are'} not a valid SMILES string. "
                   f"Please provide a valid SMILES string.")
    if not lines:
        return bad_msg

    opener, closer = TONE_FRAMES[detect_tone(prompt) if tone_mimic else "neutral"]
    parts = [opener] + lines
    if outcome["note"]:
        parts.append(outcome["note"])
    if bad_msg:
        parts.append(bad_msg)
    if closer:
        parts.append(closer)
    return "\n".join(parts)


def maybe_open_images(outcome, toolbox):
    """On macOS, pop the drawn PNG open in Preview (only when a human is at the terminal)."""
    if sys.platform != "darwin" or not sys.stdin.isatty():
        return
    for prop, smi in outcome["queries"]:
        if prop == "draw":
            path = toolbox.call("draw", smi).get("path")
            if path:
                subprocess.run(["open", path], check=False)


# ===========================================================================
# 5. Main chat loop
# ===========================================================================
def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = "Qwen/Qwen3-4B"
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32 if device == "cpu" else torch.float16

    print(f"Loading {model_id} on {device} (first run downloads the weights, this can take a while)...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
    llm_parse = make_llm_parser(tokenizer, model, device)

    toolbox = ToolBox(use_mcp=True)
    memory = Memory()
    print(f"Chemistry tools running via: {toolbox.mode}")
    print("Ask about MW, logP, TPSA, H-bond donors/acceptors, rotatable bonds, rings, aromatic rings "
          "of a SMILES string. Extras: 'is CCO drug-like?', 'draw CCO', follow-ups like 'how about CCN?'. "
          "Type 'reset' to clear memory, 'quit' to exit.")
    try:
        while True:
            try:
                prompt = input("\nPrompt (type 'quit' to exit): ")
            except EOFError:
                break
            cmd = prompt.strip().lower()
            if cmd in {"quit", "exit"}:
                break
            if cmd in {"reset", "clear memory"}:
                memory.reset()
                print("Memory cleared.")
                continue
            if not cmd:
                continue

            outcome = interpret(prompt, memory, llm_parse)
            print(build_reply(prompt, outcome, toolbox))
            maybe_open_images(outcome, toolbox)

            if outcome["queries"]:  # update memory only after a successful answer
                memory.smiles = outcome["queries"][-1][1]
                memory.properties = [p for p in dict.fromkeys(p for p, _ in outcome["queries"])]
    except KeyboardInterrupt:
        pass
    finally:
        toolbox.close()


if __name__ == "__main__":
    if "--server" in sys.argv:
        run_server()
    else:
        main()
