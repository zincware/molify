import numpy.testing as npt
import pytest
from rdkit import Chem

import molify

ALLYL_VINYL_ETHER = "[CH2:1]=[CH:2][O:3][CH2:4][CH:5]=[CH2:6]"
ALLYL_VINYL_ETHER_MAP = [1, 2, 3, 4, 5, 6] + [0] * 8


@pytest.fixture
def ether():
    return molify.smiles2atoms(ALLYL_VINYL_ETHER)


def atom_map_of(mol: Chem.Mol) -> list[int]:
    return [atom.GetAtomMapNum() for atom in mol.GetAtoms()]


@pytest.mark.parametrize(
    ("smiles", "symbols", "atom_map"),
    [
        (ALLYL_VINYL_ETHER, "C2OC3H8", ALLYL_VINYL_ETHER_MAP),
        ("C[OH:7]", "COH4", [0, 7, 0, 0, 0, 0]),
        ("[H:3][O:1][H:2]", "HOH", [3, 1, 2]),
        ("[H:4][CH2:1][OH:2]", "HCOH3", [4, 1, 2, 0, 0, 0]),
        ("[H][O:1][H:2]", "OH2", [1, 2, 0]),
    ],
)
def test_smiles2conformers_keeps_atom_map(smiles, symbols, atom_map):
    for atoms in molify.smiles2conformers(smiles, numConfs=2):
        assert str(atoms.symbols) == symbols
        assert atoms.arrays["atom_map"].tolist() == atom_map
        assert atoms.arrays["atom_map"].dtype.kind == "i"
        assert atoms.info["smiles"] == smiles


@pytest.mark.parametrize(
    "smiles",
    [
        "CCO",
        "[H]O[H]",
        "[H][H]",
        "[2H]OC",
        "[H]C([H])([H])[H]",
        "C[C@]([H])(O)F",
        "C[C@H](O)F",
        "[H]/C(F)=C/F",
        "F/C=C\\F",
        "c1ccc2[nH]ccc2c1",
        "[NH3+]CC([O-])=O",
        "CC(=O)NC(C)C(=O)NC",
        "O=S(=O)([N-]S(=O)(=O)F)F",
    ],
)
def test_smiles_without_numbers_are_unchanged(smiles):
    atoms = molify.smiles2atoms(smiles)
    reference = molify.rdkit2ase(Chem.MolFromSmiles(smiles))
    assert "atom_map" not in atoms.arrays
    npt.assert_array_equal(atoms.numbers, reference.numbers)
    npt.assert_array_equal(atoms.positions, reference.positions)
    assert atoms.info["connectivity"] == reference.info["connectivity"]


def test_pf6_with_atom_map():
    smiles = "[F:2][P-:1]([F:3])([F:4])([F:5])([F:6])[F:7]"
    frames = molify.smiles2conformers(smiles, numConfs=2)
    assert len(frames) == 2
    for atoms in frames:
        assert atoms.arrays["atom_map"].tolist() == [2, 1, 3, 4, 5, 6, 7]
        assert str(atoms.symbols) == "FPF5"
        assert atoms.get_initial_charges().tolist() == [0, -1, 0, 0, 0, 0, 0]
        npt.assert_allclose(atoms.get_distances(1, [0, 2, 3, 4, 5, 6]), 1.57)
        angles = [atoms.get_angle(0, 1, i) for i in range(2, 7)]
        npt.assert_allclose(sorted(angles), [90, 90, 90, 90, 180])


def test_rdkit2ase_keeps_atom_map():
    atoms = molify.rdkit2ase(Chem.MolFromSmiles(ALLYL_VINYL_ETHER))
    assert atoms.arrays["atom_map"].tolist() == ALLYL_VINYL_ETHER_MAP


@pytest.mark.parametrize("remove_connectivity", [True, False])
def test_ase2rdkit_keeps_atom_map(ether, remove_connectivity):
    if remove_connectivity:
        del ether.info["connectivity"]
    mol = molify.ase2rdkit(ether)
    assert atom_map_of(mol) == ALLYL_VINYL_ETHER_MAP
    assert Chem.MolToSmiles(Chem.RemoveHs(mol)) == ALLYL_VINYL_ETHER


@pytest.mark.parametrize("remove_connectivity", [True, False])
def test_networkx_round_trip_keeps_atom_map(ether, remove_connectivity):
    if remove_connectivity:
        del ether.info["connectivity"]
    graph = molify.ase2networkx(ether)
    assert [graph.nodes[n]["atom_map"] for n in graph] == ALLYL_VINYL_ETHER_MAP
    atoms = molify.networkx2ase(graph)
    assert atoms.arrays["atom_map"].tolist() == ALLYL_VINYL_ETHER_MAP


def test_rdkit2networkx_round_trip_keeps_atom_map():
    graph = molify.rdkit2networkx(Chem.MolFromSmiles(ALLYL_VINYL_ETHER))
    assert [graph.nodes[n]["atom_map"] for n in graph] == ALLYL_VINYL_ETHER_MAP
    assert atom_map_of(molify.networkx2rdkit(graph)) == ALLYL_VINYL_ETHER_MAP


def test_networkx2ase_fills_nodes_without_atom_map(ether):
    graph = molify.ase2networkx(ether)
    del graph.nodes[0]["atom_map"]
    atoms = molify.networkx2ase(graph)
    assert atoms.arrays["atom_map"].tolist() == [0, *ALLYL_VINYL_ETHER_MAP[1:]]


def test_graphs_without_numbers_have_no_atom_map():
    graphs = [
        molify.ase2networkx(molify.smiles2atoms("CCO")),
        molify.rdkit2networkx(Chem.MolFromSmiles("CCO")),
    ]
    for graph in graphs:
        assert not any("atom_map" in data for _, data in graph.nodes(data=True))
    assert "atom_map" not in molify.networkx2ase(graphs[0]).arrays


@pytest.mark.parametrize("hydrogens", ["exclude", "include", "isolated"])
@pytest.mark.parametrize("mapped_only", [True, False])
@pytest.mark.parametrize("pattern", ["C=C", "[C:2][C:1]", "[#6:1][O:2]", "[H]C"])
def test_match_substructure_ignores_atom_map(ether, pattern, mapped_only, hydrogens):
    plain = ether.copy()
    del plain.arrays["atom_map"]
    matches = [
        molify.match_substructure(
            molify.ase2rdkit(atoms), pattern, hydrogens, mapped_only
        )
        for atoms in (ether, plain)
    ]
    assert matches[0] == matches[1]
    assert matches[0]


def test_structure_tools_keep_atom_map(ether, extxyz_roundtrip):
    water = molify.smiles2conformers("O", 1)
    expected = [0] * 6 + ALLYL_VINYL_ETHER_MAP
    box = molify.pack([water, [ether]], [2, 1], density=500)
    assert box.arrays["atom_map"].tolist() == expected

    fragments = [f.arrays["atom_map"].tolist() for f in molify.iter_fragments(box)]
    assert fragments == [[0] * 3, [0] * 3, ALLYL_VINYL_ETHER_MAP]

    repeated = molify.repeat(box, (2, 1, 1))
    assert repeated.arrays["atom_map"].tolist() == expected * 2

    compressed = molify.compress(box, density=600)
    assert compressed.arrays["atom_map"].tolist() == expected

    restored = extxyz_roundtrip(box)
    npt.assert_array_equal(restored.arrays["atom_map"], expected)
    assert atom_map_of(molify.ase2rdkit(restored)) == expected


def test_pack_without_numbers_has_no_atom_map():
    box = molify.pack([molify.smiles2conformers("O", 1)], [2], density=500)
    assert "atom_map" not in box.arrays
