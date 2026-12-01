# Chemical Information Q&A Agent

**Group members:** Replace this line with all group member names.

## Running the agent

Create and activate the supplied environment, then run:

```bash
conda env create -f environment.yml
conda activate cdd203-hw2
python Homework2.py
```

The first run downloads `Qwen/Qwen3-4B`. Type `quit` or `exit` to stop.

## Prompt design and RDKit routing

The system prompt treats Qwen as an intent parser rather than a chemistry calculator. It asks for structured JSON listing the requested supported properties and SMILES strings, and directs the model to recognize paraphrases and minor spelling errors. Python validates the parsed response, checks SMILES with RDKit, and computes values with RDKit descriptor functions. A deterministic phrase/typo recognizer provides a fallback if the model response is not valid JSON. Missing or invalid SMILES prompt the user for a valid string; unsupported requests are redirected to the supported property list. Multiple requested properties are returned together.

## Additional features

**Conversation memory:** The agent retains the last successful SMILES and requested properties during the current run. Follow-up requests such as `and logP?` reuse the remembered molecule, while `How about for CCO?` applies the previously requested property to the new SMILES. Memory is held in ordinary Python variables and resets when the program exits. Try a property request with a SMILES, then enter one of those follow-ups.

**Multi-molecule comparison:** When a request contains multiple valid SMILES strings, the agent calculates all eight supported descriptors for each molecule and prints the results in a comparison table. Try `Compare CCO and c1ccccc1`. The calculations use the same RDKit descriptor functions as single-molecule requests.

## Generative AI use

Generative AI was used as a development aid for drafting and reviewing parts of the agent implementation, test cases, and this documentation. The agent itself uses Qwen to interpret user requests; RDKit, not the language model, calculates the chemical properties. Review and edit this reflection so it accurately describes the group's actual use of generative AI.
