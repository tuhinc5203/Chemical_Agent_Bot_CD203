# Chemical Information Chatbot Agent

## Group Members

- Awani Gadre
- Anya Weeranarawat
- Tuhin Chatterjee
- Elliot Ou

## Setup and Usage

Create and activate the pinned homework environment:

```bash
conda env create -f environment.yml
conda activate cdd203-hw2
python Homework2.py
```

The first run downloads `Qwen/Qwen3-4B` from Hugging Face, which can take several minutes or longer depending on the connection. Later runs use cached model weights, but startup still loads the model into memory before the prompt loop begins.

In the chatbot, type `quit` or `exit` to stop. Type `clear`, `reset`, `clear memory`, `reset memory`, or `start over` to erase the current conversational memory without reloading Qwen.

## Design Writeup

The system prompt instructs Qwen to interpret each user message into JSON only, using a small schema with ordinary property `tasks`, molecule `comparisons`, missing-SMILES flags, unsupported-request flags, and clarification flags. Qwen is responsible for interpreting free-text phrasing, synonyms, abbreviations, misspellings, noisy punctuation, and follow-up wording, but it is not allowed to provide chemical values. The Python code parses the model output with `json.loads`, validates required fields and types, checks property names against the fixed RDKit allowlist, validates SMILES provenance, and allows one bounded retry if Qwen returns malformed or schema-invalid JSON.

All numerical chemistry values come from RDKit, not Qwen. The fixed allowlist maps the eight supported canonical properties to RDKit functions: molecular weight, logP, TPSA, hydrogen bond donors, hydrogen bond acceptors, rotatable bonds, rings, and aromatic rings. Python validates every proposed SMILES with `Chem.MolFromSmiles`, rejects unsupported properties without dynamic lookup, revalidates any task or comparison created by narrow Python fallbacks, and formats results deterministically with units where appropriate.

## Extra Features

Feature 1: Conversational memory. The agent maintains explicit Python session state for the last successfully answered molecule or molecules and requested properties. This supports follow-ups such as `What is the molecular weight of CCO?` followed by `How about for CCC?`, and `What is the logP of CCO?` followed by `And its TPSA?`. Memory is updated only after successful RDKit answers, invalid or unrelated requests do not overwrite it, explicit current-prompt molecules and properties take priority, and ambiguous follow-ups such as `its` after multiple previous molecules ask for clarification. The grader can reset memory with `reset` or `clear`.

Feature 2: Molecule comparison. The agent supports prompts such as `Compare the logP of CCO and c1ccccc1.`, `Which has higher molecular weight, CCO or CCC?`, and `Which has fewer rings, CCO or c1ccccc1?`. Qwen identifies the comparison request, but Python computes both RDKit values and determines higher, lower, or equal using unrounded values with a small floating-point tolerance. The output shows both values and the comparison result. These comparisons are numeric property comparisons only and do not imply that one molecule is safer, healthier, or a better drug.

Feature 3: Chemical name-to-SMILES conversion. Users can ask about a molecule by name instead of providing its SMILES string, using prompts such as What is the molecular weight of ethanol? or What is the logP of benzene?. The agent resolves the chemical name to a SMILES representation, validates it with RDKit, and calculates the requested properties through the existing RDKit tools. The response includes the resolved SMILES so the user can see which structure was used. If the name cannot be resolved or is ambiguous, the agent asks for clarification or a valid SMILES string rather than guessing the molecular structure.

Only three features were intentionally added to the agent to minimize the risk of expanding its behavior beyond the eight defined topic areas and potentially reducing its reliability on the required test questions.

## Generative AI Use

OpenCode/ChatGPT was used to help plan the implementation, inspect the assignment requirements, write and revise `Homework2.py`, debug Qwen interpretation failures, add validation safeguards, and create automated tests. The generated code and tests were run locally in the provided `cdd203-hw2` environment during development.

## Testing

After activating the environment, run the unit tests:

```bash
python -m unittest -v test_homework2.py
```

The unit suite contains 17 standard-library `unittest` tests. These do not load Qwen. They cover the RDKit property layer, schema validation, SMILES validation, provenance checks, memory behavior, reset behavior, comparison logic, fallback validation, and import safety.

Run the real-Qwen integration script:

```bash
python integration_qwen_homework2.py
```

The integration script loads `Qwen/Qwen3-4B` once and runs real model-based routing checks for the PDF wording examples, all eight properties, ring distinctions, donor versus acceptor requests, charged/stereochemical/multi-fragment SMILES, missing and invalid SMILES, unrelated and mixed requests, memory, comparisons, and fallback negative cases. These tests exercise the current implementation, but they are not a claim that hidden grader tests will pass.

## Known Limitations

- SMILES provenance uses a heuristic boundary check to distinguish complete SMILES from surrounding prose. It blocks cases like extracting `CCO` from `CCOC`, but punctuation that can be both prose and valid SMILES syntax remains inherently ambiguous.
- Qwen may occasionally return malformed JSON or misinterpret a prompt. The agent retries once, then asks the user to rephrase instead of guessing.
- RDKit may print parse warnings to stderr for invalid SMILES strings such as unclosed rings. The program handles those invalid molecules safely and returns a user-facing validation message.
