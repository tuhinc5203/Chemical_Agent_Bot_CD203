# ---------------------------------------------------------------------------
# RDKit + PubChem MCP server
# ---------------------------------------------------------------------------
# A small Model Context Protocol (MCP) server that exposes chemistry tools.
# Homework2.py launches this file as a subprocess and talks to it over stdio,
# so all RDKit / PubChem work happens behind a standard tool interface.
#
# Tools:
#   - compute_properties(smiles, properties) -> the 8 required RDKit properties
#   - name_to_smiles(name)                   -> PubChem name lookup (extra feature)
#
# You do not need to run this file yourself; Homework2.py starts it.

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from mcp.server.mcpserver import MCPServer
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors

# Silence RDKit's parse-error spam on stderr; invalid SMILES are reported
# back to the agent through the tool result instead.
RDLogger.DisableLog("rdApp.*")

mcp = MCPServer("rdkit-chem-tools", log_level="WARNING")

# property key -> (function computing it from an RDKit Mol, rounding digits)
PROPERTY_FUNCS = {
    "molecular_weight": (Descriptors.MolWt, 2),
    "logp": (Crippen.MolLogP, 2),
    "tpsa": (rdMolDescriptors.CalcTPSA, 2),
    "h_bond_donors": (Lipinski.NumHDonors, None),
    "h_bond_acceptors": (Lipinski.NumHAcceptors, None),
    "rotatable_bonds": (Lipinski.NumRotatableBonds, None),
    "ring_count": (rdMolDescriptors.CalcNumRings, None),
    "aromatic_ring_count": (rdMolDescriptors.CalcNumAromaticRings, None),
}


@mcp.tool()
def compute_properties(smiles: str, properties: list[str]) -> dict:
    """Compute RDKit properties for a SMILES string.

    Valid property keys: molecular_weight, logp, tpsa, h_bond_donors,
    h_bond_acceptors, rotatable_bonds, ring_count, aromatic_ring_count.
    Returns {"valid": bool, "smiles": str, "results": {key: value}}.
    """
    mol = Chem.MolFromSmiles(smiles) if smiles and smiles.strip() else None
    if mol is None:
        return {"valid": False, "smiles": smiles, "results": {}}
    results = {}
    for key in properties:
        if key not in PROPERTY_FUNCS:
            continue
        func, digits = PROPERTY_FUNCS[key]
        value = func(mol)
        results[key] = round(float(value), digits) + 0.0 if digits is not None else int(value)
    return {"valid": True, "smiles": smiles, "results": results}


PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest"
ESPELL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/espell.fcgi"


def _get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "chem-qa-agent"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.read().decode()


def _get_json(url: str):
    return json.loads(_get(url))


def _spell_correct(name: str):
    """NCBI ESpell: suggested spelling for a PubChem compound query (or None)."""
    for attempt in range(3):  # ESpell occasionally returns a transient <ERROR>; retry
        xml = _get(f"{ESPELL}?db=pccompound&term={urllib.parse.quote(name)}")
        match = re.search(r"<CorrectedQuery>([^<]+)</CorrectedQuery>", xml)
        if match:
            return match.group(1).strip()
        if "<ERROR>" not in xml:
            return None
        time.sleep(0.5)
    return None


def _pubchem_smiles(name: str):
    url = (f"{PUBCHEM}/pug/compound/name/{urllib.parse.quote(name)}"
           "/property/IsomericSMILES,SMILES,CanonicalSMILES/JSON")
    try:
        props = _get_json(url)["PropertyTable"]["Properties"][0]
    except (urllib.error.HTTPError, KeyError, IndexError):
        return None
    # PubChem has renamed these fields over time, so accept any of them.
    for field in ("IsomericSMILES", "SMILES", "CanonicalSMILES", "ConnectivitySMILES"):
        if props.get(field):
            return props[field]
    return None


@mcp.tool()
def name_to_smiles(name: str) -> dict:
    """Look up a chemical/drug name (e.g. "aspirin") on PubChem and return its SMILES.

    Misspelled names (e.g. "ibuprofin") are corrected with NCBI's ESpell service.
    Returns {"found": bool, "query": str, "matched_name": str, "smiles": str, "error": str}.
    """
    query = name.strip()
    try:
        smiles = _pubchem_smiles(query)
        matched = query
        if smiles is None:
            corrected = _spell_correct(query)
            if corrected and corrected.lower() != query.lower():
                matched = corrected
                smiles = _pubchem_smiles(corrected)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"found": False, "query": query, "matched_name": "", "smiles": "",
                "error": f"could not reach PubChem ({exc})"}
    if smiles is None:
        return {"found": False, "query": query, "matched_name": "", "smiles": "", "error": "not found"}
    return {"found": True, "query": query, "matched_name": matched, "smiles": smiles, "error": ""}


if __name__ == "__main__":
    mcp.run()  # stdio transport
