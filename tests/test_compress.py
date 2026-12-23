import ase
import numpy as np
import pytest

import molify
from molify.utils import calculate_density, fragment_indices

TRICLINIC = [[12.0, 0.0, 0.0], [4.0, 11.0, 0.0], [3.0, 2.0, 10.0]]


def test_compress():
    water = molify.smiles2conformers("O", 1)
    # pack a box
    atoms = molify.pack([water], [10], density=500)

    density = calculate_density(atoms)
    assert density == pytest.approx(500, abs=0.01)

    compressed_atoms = molify.compress(
        atoms,
        density=1000,
    )

    density = calculate_density(compressed_atoms)
    assert density == pytest.approx(1000, abs=0.01)


def test_compress_freeze():
    water = molify.smiles2conformers("O", 1)
    # pack a box
    atoms = molify.pack([water], [10], density=500)

    density = calculate_density(atoms)
    assert density == pytest.approx(500, abs=0.01)

    compressed_atoms = molify.compress(
        atoms,
        density=1000,
        freeze_molecules=True,
    )
    # compressed_atoms = atoms

    density = calculate_density(compressed_atoms)
    assert density == pytest.approx(1000, abs=0.01)
    # iterate all the OH bonds and ensure they are not compressed
    all_molecules = list(molify.iter_fragments(compressed_atoms))
    assert len(all_molecules) == 10
    ref_water = water[0].copy()
    for molecule in all_molecules:
        # get the indices of the O and H atoms
        assert len(molecule) == 3
        for idx, atom in enumerate(molecule):
            if atom.symbol == "O":
                # test the O-H distance
                if idx == 0:
                    assert molecule.get_distance(0, 1) == pytest.approx(
                        ref_water.get_distance(0, 1), abs=0.1
                    )
                else:
                    assert molecule.get_distance(1, 2) == pytest.approx(
                        ref_water.get_distance(0, 1), abs=0.1
                    )


@pytest.mark.parametrize(
    "cell", [np.diag([12.0, 11.0, 10.0]), TRICLINIC], ids=["orthorhombic", "triclinic"]
)
def test_compress_freeze_single_atoms_scale_with_cell(cell):
    atoms = ase.Atoms("Ar20", cell=cell, pbc=True)
    atoms.set_scaled_positions(np.random.default_rng(0).random((20, 3)))
    atoms.info["connectivity"] = []

    frozen = molify.compress(atoms, density=1500, freeze_molecules=True)
    scaled = molify.compress(atoms, density=1500)

    np.testing.assert_allclose(frozen.positions, scaled.positions, atol=1e-10)
    np.testing.assert_allclose(frozen.cell, scaled.cell)


def test_compress_freeze_triclinic_molecules():
    water = molify.smiles2conformers("O", 1)
    ethanol = molify.smiles2conformers("CCO", 1)
    atoms = molify.pack([water, ethanol], [6, 4], density=500)
    atoms.set_cell(TRICLINIC, scale_atoms=False)

    compressed = molify.compress(atoms, density=1000, freeze_molecules=True)

    molecules = fragment_indices(atoms)
    assert len(molecules) == 10
    for indices in molecules:
        before, after = atoms[indices], compressed[indices]
        np.testing.assert_allclose(
            after.get_center_of_mass(scaled=True),
            before.get_center_of_mass(scaled=True),
            atol=1e-10,
        )
        np.testing.assert_allclose(
            after.get_all_distances(), before.get_all_distances(), atol=1e-10
        )
