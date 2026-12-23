import dataclasses
import json

import pytest

import molify

PHI = "[C:1](=O)[N:2][C:3][C:4](=O)N"


def test_atom_selector_is_abstract():
    with pytest.raises(TypeError, match="abstract"):
        molify.AtomSelector()


def test_smarts_selector_is_an_atom_selector():
    assert isinstance(molify.SMARTSSelector("[OH2]"), molify.AtomSelector)


def test_smarts_selector_applies_to_any_structure(ethanol_water, alanine_dipeptide):
    selector = molify.SMARTSSelector("[OH2]", hydrogens="include")

    assert selector.select(ethanol_water) == [[18, 19, 20], [21, 22, 23]]
    assert selector.select(alanine_dipeptide) == []


def test_smarts_selector_json_round_trip():
    selector = molify.SMARTSSelector(PHI, hydrogens="include")

    text = json.dumps(dataclasses.asdict(selector))

    assert molify.SMARTSSelector(**json.loads(text)) == selector


def test_smarts_selector_is_frozen_and_hashable():
    selector = molify.SMARTSSelector(PHI)

    assert len({selector, molify.SMARTSSelector(PHI)}) == 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        selector.pattern = "[OH2]"


def test_smarts_selector_one_group_per_match():
    peptide = molify.smiles2atoms("CC(=O)NC(C)C(=O)NC(C)C(=O)NC(C)C(=O)NC")

    groups = molify.SMARTSSelector(PHI).select(peptide)

    assert groups == [[1, 3, 4, 6], [6, 8, 9, 11], [11, 13, 14, 16]]


def test_smarts_selector_orders_by_atom_number(alanine_dipeptide):
    selector = molify.SMARTSSelector("[C:4](=O)[N:3][C:2][C:1](=O)N")

    assert selector.select(alanine_dipeptide) == [[6, 4, 3, 1]]


@pytest.mark.parametrize("hydrogens", ["include", "exclude", "isolated"])
def test_smarts_selector_hydrogens(ethanol_water, hydrogens):
    mol = molify.ase2rdkit(ethanol_water)
    expected = molify.match_substructure(mol, "CCO", hydrogens=hydrogens)

    groups = molify.SMARTSSelector("CCO", hydrogens=hydrogens).select(ethanol_water)

    assert groups == [list(match) for match in expected]
    assert len(groups) == 2


def test_smarts_selector_invalid_pattern(ethanol_water):
    with pytest.raises(ValueError, match="Invalid SMARTS"):
        molify.SMARTSSelector("[C").select(ethanol_water)


@pytest.mark.parametrize(
    ("smiles", "whole_molecule"),
    [("CCO", True), ("CCCO", False), ("CCOCC", False), ("OCCO", False)],
)
def test_smarts_selector_whole_molecule(smiles, whole_molecule):
    atoms = molify.smiles2atoms(smiles)

    assert molify.SMARTSSelector("CCO").select(atoms)
    ethanol = molify.SMARTSSelector("[CH3][CH2][OH]", hydrogens="include")
    groups = [sorted(group) for group in ethanol.select(atoms)]
    assert groups == ([list(range(len(atoms)))] if whole_molecule else [])
