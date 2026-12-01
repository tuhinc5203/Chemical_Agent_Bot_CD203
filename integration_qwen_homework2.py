from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors

from Homework2 import answer_prompt, create_session_state, load_qwen


ALL_PROPERTIES = [
    "molecular_weight",
    "logp",
    "tpsa",
    "hydrogen_bond_donors",
    "hydrogen_bond_acceptors",
    "rotatable_bonds",
    "rings",
    "aromatic_rings",
]


def assert_close(actual, expected):
    assert abs(actual - expected) < 1e-9, f"expected {expected}, got {actual}"


def find_task(structured, smiles):
    for task in structured["tasks"]:
        if task["smiles"] == smiles:
            return task
    raise AssertionError(f"No task for {smiles}: {structured}")


def run_prompt(tokenizer, model, prompt, state=None):
    if state is None:
        state = create_session_state()
    structured, answer = answer_prompt(prompt, tokenizer, model, session_state=state)
    print("-" * 80)
    print("PROMPT:", prompt)
    print("INTERPRETED:", structured)
    print("ANSWER:")
    print(answer)
    print("STATE:", state)
    assert structured["ok"], structured
    return structured, answer, state


def assert_task_properties(tokenizer, model, prompt, expected):
    structured, answer, _ = run_prompt(tokenizer, model, prompt)
    assert structured["comparisons"] == [], structured
    for smiles, properties in expected.items():
        task = find_task(structured, smiles)
        assert task["properties"] == properties, structured
        assert f"For {smiles}:" in answer, answer
    return structured, answer


def test_pdf_equivalent_wording(tokenizer, model):
    prompts = [
        "Calculate the molecular weight of CCO and logP of c1ccccc1.",
        "Do you happen to know the molecular weight of CCO and the logP of c1ccccc1?",
        "Please, tell me: mol. weight of CCO. Also, I'd like to know the lipophilicity of c1ccccc1.",
        "what is molecular wght of CCO………………….and lphilicity of::: c1ccccc1??????!!!!!!!",
    ]
    for prompt in prompts:
        assert_task_properties(tokenizer, model, prompt, {
            "CCO": ["molecular_weight"],
            "c1ccccc1": ["logp"],
        })


def test_all_eight_properties(tokenizer, model):
    prompt = "Give molecular weight, logP, TPSA, hydrogen bond donors, hydrogen bond acceptors, rotatable bonds, rings, and aromatic rings for CCO."
    structured, answer = assert_task_properties(tokenizer, model, prompt, {"CCO": ALL_PROPERTIES})
    mol = Chem.MolFromSmiles("CCO")
    assert "46.069 g/mol" in answer, answer
    assert_close(Descriptors.MolWt(mol), 46.069)
    assert structured["tasks"][0]["properties"] == ALL_PROPERTIES


def test_ring_distinction(tokenizer, model):
    prompt = "Give total rings and aromatic rings for C1CCCCC1 and c1ccccc1."
    structured, answer = run_prompt(tokenizer, model, prompt)[0:2]
    for smiles in ["C1CCCCC1", "c1ccccc1"]:
        task = find_task(structured, smiles)
        assert task["properties"] == ["rings", "aromatic_rings"], structured
        assert f"For {smiles}:" in answer, answer
    assert "aromatic rings: 0" in answer, answer
    assert "aromatic rings: 1" in answer, answer


def test_donors_acceptors(tokenizer, model):
    structured, answer = assert_task_properties(tokenizer, model, "Give hydrogen bond donors and acceptors for CCO.", {"CCO": ["hydrogen_bond_donors", "hydrogen_bond_acceptors"]})
    assert "hydrogen bond donors: 1" in answer, answer
    assert "hydrogen bond acceptors: 1" in answer, answer


def test_special_smiles(tokenizer, model):
    for smiles in ["[NH4+]", "N[C@@H](C)C(=O)O", "CCO.[Na+]"]:
        structured, answer = assert_task_properties(tokenizer, model, f"Give molecular weight and logP for {smiles}.", {smiles: ["molecular_weight", "logp"]})
        mol = Chem.MolFromSmiles(smiles)
        assert_close(structured["tasks"] and Descriptors.MolWt(mol), Descriptors.MolWt(mol))
        assert f"For {smiles}:" in answer, answer


def test_missing_invalid_unrelated_mixed(tokenizer, model):
    structured, answer, _ = run_prompt(tokenizer, model, "What is the molecular weight?")
    assert structured["needs_smiles"], structured
    assert "SMILES" in answer, answer

    structured, answer, _ = run_prompt(tokenizer, model, "What is the molecular weight of C1CC?")
    assert find_task(structured, "C1CC")["properties"] == ["molecular_weight"]
    assert "not a valid SMILES" in answer, answer

    structured, answer, _ = run_prompt(tokenizer, model, "Write me a poem.")
    assert structured["unsupported"], structured
    assert "I cannot help" in answer, answer

    structured, answer, _ = run_prompt(tokenizer, model, "Give the molecular weight of CCO and tell me tomorrow's weather.")
    assert structured["unsupported"], structured
    assert find_task(structured, "CCO")["properties"] == ["molecular_weight"]
    assert "weather" in answer, answer

    structured, answer, _ = run_prompt(tokenizer, model, "Give molecular weight for CCO and C1CC.")
    assert find_task(structured, "CCO")["properties"] == ["molecular_weight"]
    assert find_task(structured, "C1CC")["properties"] == ["molecular_weight"]
    assert "For CCO:" in answer and "not a valid SMILES" in answer, answer


def test_memory_and_comparison(tokenizer, model):
    state = create_session_state()
    run_prompt(tokenizer, model, "What is the molecular weight of CCO?", state)
    structured, answer, state = run_prompt(tokenizer, model, "How about for CCC?", state)
    assert find_task(structured, "CCC")["properties"] == ["molecular_weight"]
    assert state["last_molecules"] == ["CCC"]

    state = create_session_state()
    run_prompt(tokenizer, model, "What is the logP of CCO?", state)
    structured, answer, state = run_prompt(tokenizer, model, "And its TPSA?", state)
    assert find_task(structured, "CCO")["properties"] == ["tpsa"]

    structured, answer, _ = run_prompt(tokenizer, model, "Compare the logP of CCO and c1ccccc1.")
    assert structured["comparisons"][0] == {"smiles": ["CCO", "c1ccccc1"], "properties": ["logp"], "direction": "compare"}
    assert "c1ccccc1 has the higher value" in answer, answer

    structured, answer, _ = run_prompt(tokenizer, model, "Which has higher molecular weight, CCO or CCC?")
    assert structured["comparisons"][0]["properties"] == ["molecular_weight"]
    assert "CCO has the higher value" in answer, answer

    structured, answer, _ = run_prompt(tokenizer, model, "Which has fewer rings, CCO or c1ccccc1?")
    assert structured["comparisons"][0]["direction"] == "lower"
    assert "CCO has the lower value" in answer, answer


def test_fallback_negative_cases(tokenizer, model):
    structured, answer, _ = run_prompt(tokenizer, model, "Do not compare; just give the molecular weights of CCO and CCC.")
    assert structured["comparisons"] == [], structured
    assert len(structured["tasks"]) == 2, structured
    assert "Comparison for" not in answer, answer

    state = create_session_state()
    run_prompt(tokenizer, model, "What is the logP of CCO?", state)
    structured, answer, state = run_prompt(tokenizer, model, "Write a poem about its TPSA.", state)
    assert structured["tasks"] == [], structured
    assert state["last_molecules"] == ["CCO"], state

    state = create_session_state()
    run_prompt(tokenizer, model, "What is the logP of CCO?", state)
    structured, answer, state = run_prompt(tokenizer, model, "What is TPSA for CCC?", state)
    assert find_task(structured, "CCC")["properties"] == ["tpsa"]
    assert state["last_molecules"] == ["CCC"], state


def main():
    print("Loading Qwen once for integration tests")
    tokenizer, model = load_qwen()
    tests = [
        test_pdf_equivalent_wording,
        test_all_eight_properties,
        test_ring_distinction,
        test_donors_acceptors,
        test_special_smiles,
        test_missing_invalid_unrelated_mixed,
        test_memory_and_comparison,
        test_fallback_negative_cases,
    ]
    for test in tests:
        print("=" * 80)
        print("RUN", test.__name__)
        test(tokenizer, model)
        print("PASS", test.__name__)
    print("ALL INTEGRATION TESTS PASSED")


if __name__ == "__main__":
    main()
