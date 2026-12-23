import itertools

import numpy as np
import numpy.testing as npt
import pytest
from rdkit import Chem

from molify import ase2networkx, rdkit2ase, smiles2atoms, smiles2conformers

SMILES = (
    "C=CC=C.C=C",
    "CCO.O",
    "O.O.O",
    "[Na+].[Cl-]",
    "F[P-](F)(F)(F)(F)F.[Li+]",
    "CI.CI",
)


def molecule_indices(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    return [list(indices) for indices in Chem.GetMolFrags(mol)]


def shortest_distance(atoms, smiles):
    distances = atoms.get_all_distances()
    return min(
        distances[np.ix_(a, b)].min()
        for a, b in itertools.combinations(molecule_indices(smiles), 2)
    )


@pytest.mark.parametrize("smiles", SMILES)
def test_smiles2conformers_separates_molecules(smiles):
    for atoms in smiles2conformers(smiles, numConfs=5):
        assert shortest_distance(atoms, smiles) >= 4.0 - 1e-6


@pytest.mark.parametrize("smiles", SMILES)
def test_rdkit2ase_separates_molecules(smiles):
    atoms = rdkit2ase(Chem.MolFromSmiles(smiles))
    assert shortest_distance(atoms, smiles) >= 4.0 - 1e-6


@pytest.mark.parametrize("smiles", ("C=CC=C.C=C", "CCO.O", "O.O.O"))
def test_molecules_are_only_translated(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    Chem.rdDistGeom.EmbedMultipleConfs(mol, 1, randomSeed=42, maxAttempts=1000)
    embedded = mol.GetConformer().GetPositions()

    atoms = smiles2atoms(smiles)
    assert atoms.numbers.tolist() == [a.GetAtomicNum() for a in mol.GetAtoms()]
    for indices in molecule_indices(smiles):
        shift = atoms.positions[indices] - embedded[indices]
        npt.assert_allclose(shift, np.broadcast_to(shift[0], shift.shape), atol=1e-6)


@pytest.mark.parametrize("smiles", ("CCO.O", "CI.CI", "C=CC=C.C=C"))
def test_guessed_bonds_stay_within_molecules(smiles):
    atoms = smiles2atoms(smiles)
    expected = {(i, j) for i, j, _ in atoms.info.pop("connectivity")}
    guessed = {tuple(sorted(edge)) for edge in ase2networkx(atoms).edges}
    assert guessed == {tuple(sorted(edge)) for edge in expected}
