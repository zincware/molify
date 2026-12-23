import re

import numpy as np
import numpy.testing as npt
import pytest
from rdkit import Chem

import molify

CLAISEN = (
    "[CH2:1]=[CH:2][O:3][CH2:4][CH:5]=[CH2:6]>>[CH2:4]=[CH:5][CH2:6][CH2:1][CH:2]=[O:3]"
)
DIELS_ALDER = (
    "[CH2:1]=[CH:2][CH:3]=[CH2:4].[CH2:5]=[CH2:6]"
    ">>[CH2:1]1[CH:2]=[CH:3][CH2:4][CH2:5][CH2:6]1"
)
KETO_ENOL = "[H:4][CH2:1][CH:2]=[O:3]>>[CH2:1]=[CH:2][O:3][H:4]"
SN2 = "[Cl-:9].[CH3:2][Br:5]>>[Cl:9][CH3:2].[Br-:5]"
PF6 = (
    "[F:2][P:1]([F:3])([F:4])([F:5])[F:6].[F-:7]"
    ">>[F:7][P-:1]([F:2])([F:3])([F:4])([F:5])[F:6]"
)
ZINC_AMMINE = "[NH3:2].[Zn+2:1]>>[NH3:2]->[Zn+2:1]"


def hydrogen_parents(atoms) -> dict[int, int]:
    parents = {}
    for i, j, _ in atoms.info["connectivity"]:
        for hydrogen, parent in ((i, j), (j, i)):
            if atoms.numbers[hydrogen] == 1:
                parents[hydrogen] = parent
    return parents


@pytest.mark.parametrize(
    ("reaction", "symbols", "atom_map"),
    [
        (CLAISEN, "C2OC3H8", [1, 2, 3, 4, 5, 6] + [0] * 8),
        (DIELS_ALDER, "C6H10", [1, 2, 3, 4, 5, 6] + [0] * 10),
        (KETO_ENOL, "C2OH4", [1, 2, 3, 4, 0, 0, 0]),
        (SN2, "CBrClH3", [2, 5, 9, 0, 0, 0]),
        (PF6, "PF6", [1, 2, 3, 4, 5, 6, 7]),
        (ZINC_AMMINE, "ZnNH3", [1, 2, 0, 0, 0]),
    ],
)
def test_both_sides_share_one_atom_order(reaction, symbols, atom_map):
    sides = molify.reaction2atoms(reaction)
    for atoms, smiles in zip(sides, reaction.split(">>"), strict=True):
        assert str(atoms.symbols) == symbols
        assert atoms.arrays["atom_map"].tolist() == atom_map
        assert atoms.info["smiles"] == smiles


@pytest.mark.parametrize(
    "reaction",
    [
        "([Na+:1].[Cl-:2])>>[Na:1][Cl:2]",
        "[Na+:1].[Cl-:2]>>[Na:1][Cl:2] |f:0.1|",
    ],
)
def test_reads_fragment_groups(reaction):
    reactant, product = molify.reaction2atoms(reaction)
    assert reactant.info["smiles"] == "[Na+:1].[Cl-:2]"
    assert product.info["smiles"] == "[Na:1][Cl:2]"
    assert str(reactant.symbols) == str(product.symbols) == "NaCl"


@pytest.mark.parametrize("reaction", [CLAISEN, DIELS_ALDER, SN2, ZINC_AMMINE])
def test_hydrogens_stay_on_their_atom(reaction):
    reactant, product = molify.reaction2atoms(reaction)
    assert hydrogen_parents(reactant) == hydrogen_parents(product)


def test_numbered_hydrogen_moves():
    keto, enol = molify.reaction2atoms(KETO_ENOL)
    before, after = hydrogen_parents(keto), hydrogen_parents(enol)
    assert (before.pop(3), after.pop(3)) == (0, 2)
    assert before == after


@pytest.mark.parametrize("reaction", [CLAISEN, DIELS_ALDER, SN2])
def test_connectivity_and_charges_follow_the_new_order(reaction):
    for atoms, smiles in zip(
        molify.reaction2atoms(reaction), reaction.split(">>"), strict=True
    ):
        found = Chem.MolToSmiles(Chem.RemoveHs(molify.ase2rdkit(atoms)))
        assert found == Chem.CanonSmiles(smiles)


def test_stereo_centre_survives_the_new_order():
    reaction = "[F:4][C@H:3]([Cl:2])[Br:1]>>[F:4][C@@H:3]([Cl:2])[Br:1]"
    volumes = []
    for atoms in molify.reaction2atoms(reaction):
        assert str(atoms.symbols) == "BrClCFH"
        volumes.append(np.linalg.det(atoms.positions[[0, 1, 3]] - atoms.positions[2]))
    assert volumes[0] * volumes[1] < 0


def test_seed_sets_the_conformers():
    first, again, other = (molify.reaction2atoms(CLAISEN, seed=s) for s in (1, 1, 2))
    for a, b, c in zip(first, again, other, strict=True):
        npt.assert_array_equal(a.positions, b.positions)
        assert abs(a.positions - c.positions).max() > 0.1


@pytest.mark.parametrize(
    ("reaction", "message"),
    [
        ("[CH4:1]", "a reaction requires at least two > characters"),
        ("[CH4:1]>>", "reactants or products are missing in '[CH4:1]>>'"),
        ("[CH4:1]>>[CH4:1]>>[CH4:1]", "multi-step reactions not supported"),
        ("[CH4:1]>O>[CH4:1]", "agents are not supported, remove them from"),
        ("[CH4:1]>>[CH4:1", "Problems constructing product"),
        ("[CH4:1]>>[CH5:1]", "rdkit cannot parse SMILES '[CH5:1]'"),
        ("[CH3:1][CH3:1]>>[CH3:1][CH3:1]", "atom map numbers [1] occur more than once"),
        ("C[OH:1]>>C[OH:1]", "an atom C in 'C[OH:1]' needs an atom map number"),
        ("[H][H]>>[H][H]", "an atom H in '[H][H]' needs an atom map number"),
        ("[CH3:1][OH:2]>>[CH2:1]=[O:2]", "same atoms: CH4O and CH2O"),
        ("[CH3:1][OH:2]>>[CH3:2][OH:1]", "[C:1], [O:1], [C:2], [O:2] found on only"),
        (
            "[H:4][CH2:1][CH:2]=[O:3]>>[CH2:1]=[CH:2][OH:3]",
            "[H:4] found on only one side",
        ),
        (
            "[CH3:1][CH:2]=[O:3]>>[CH2:1]=[CH:2][OH:3]",
            "the number of hydrogens on atoms [1, 3] changes",
        ),
    ],
)
def test_rejects_incomplete_reactions(reaction, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        molify.reaction2atoms(reaction)
