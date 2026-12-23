import ase
import numpy as np
from rdkit import Chem

from molify.constants import GraphAttr
from molify.utils import conformers2ase, embed_conformers

_PF6_SMILES = "F[P-](F)(F)(F)(F)F"


def get_pf6() -> ase.Atoms:
    directions = np.array(
        [
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
            [0, 0, 1],
            [0, 0, -1],
        ]
    )
    p_position = np.zeros(3, dtype=float)
    f_positions = directions * 1.57

    positions = [p_position] + list(f_positions)
    symbols = ["P"] + ["F"] * 6

    atoms = ase.Atoms(symbols=symbols, positions=positions)

    atoms.info[GraphAttr.CONNECTIVITY] = [(0, i, 1.0) for i in range(1, 7)]
    atoms.info[GraphAttr.SMILES] = _PF6_SMILES
    atoms.set_initial_charges([-1] + [0] * 6)

    return atoms


def parse_smiles(smiles: str) -> Chem.Mol:
    """Parse ``smiles`` and add hydrogens, keeping those with an atom map number."""
    parser = Chem.SmilesParserParams()
    parser.removeHs = False
    mol = Chem.MolFromSmiles(smiles, parser)
    if mol is None:
        raise ValueError(f"rdkit cannot parse SMILES {smiles!r}")
    remover = Chem.RemoveHsParameters()
    remover.removeMapped = False
    return Chem.AddHs(Chem.RemoveHs(mol, remover))


def _is_pf6(mol: Chem.Mol) -> bool:
    mol = Chem.Mol(mol)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol) == _PF6_SMILES


def _place_pf6(mol: Chem.Mol, numConfs: int) -> None:  # noqa N803
    """Give ``mol`` the coordinates of :func:`get_pf6` in its own atom order."""
    phosphorus, *fluorines = get_pf6().positions
    conformer = Chem.Conformer(mol.GetNumAtoms())
    for atom in mol.GetAtoms():
        position = phosphorus if atom.GetSymbol() == "P" else fluorines.pop(0)
        conformer.SetAtomPosition(atom.GetIdx(), position)
    for _ in range(numConfs):
        mol.AddConformer(conformer, assignId=True)


def embed_atoms(
    mol: Chem.Mol,
    smiles: str,
    numConfs: int,  # noqa N803
    randomSeed: int,  # noqa N803
    maxAttempts: int,  # noqa N803
    useRandomCoords: bool,  # noqa N803
) -> list[ase.Atoms]:
    """Embed ``mol`` and return its conformers in the atom order of ``mol``."""
    if _is_pf6(mol):
        _place_pf6(mol, numConfs)
    else:
        embed_conformers(
            mol, smiles, numConfs, randomSeed, maxAttempts, useRandomCoords
        )
    return conformers2ase(mol, smiles)


def smiles2atoms(
    smiles: str,
    seed: int = 42,
    useRandomCoords: bool = False,  # noqa N803
) -> ase.Atoms:
    """Convert a SMILES string to an ASE Atoms object.

    Parameters
    ----------
    smiles : str
        The SMILES string to convert.
    seed : int, optional
        Random seed for conformer generation (default is 42).
    useRandomCoords : bool, optional
        Start the embedding from random coordinates instead of the eigenvectors
        of the distance matrix (default is False). Long chains, such as
        n-alkanes from about C56 on, often embed only this way.

    Returns
    -------
    ase.Atoms
        The generated Atoms object (first conformer).

    Raises
    ------
    ValueError
        If RDKit fails to parse or embed ``smiles``.

    Notes
    -----
    This is a convenience wrapper around smiles2conformers that returns
    just the first conformer. See there for the atom order and for SMILES with
    atom map numbers.

    Examples
    --------
    >>> from molify import smiles2atoms
    >>> import ase
    >>> atoms = smiles2atoms("CCO")
    >>> isinstance(atoms, ase.Atoms)
    True
    """
    return smiles2conformers(smiles, 1, seed, useRandomCoords=useRandomCoords)[0]


def smiles2conformers(
    smiles: str,
    numConfs: int,  # noqa N803
    randomSeed: int = 42,  # noqa N803
    maxAttempts: int = 1000,  # noqa N803
    useRandomCoords: bool = False,  # noqa N803
) -> list[ase.Atoms]:
    """Generate multiple molecular conformers from a SMILES string.

    Parameters
    ----------
    smiles : str
        The SMILES string to convert.
    numConfs : int
        Number of conformers to generate.
    randomSeed : int, optional
        Random seed for conformer generation (default is 42).
    maxAttempts : int, optional
        Maximum number of embedding attempts (default is 1000).
    useRandomCoords : bool, optional
        Start each embedding from random coordinates instead of the
        eigenvectors of the distance matrix (default is False). Long chains,
        such as n-alkanes from about C56 on, often embed only this way.

    Returns
    -------
    list[ase.Atoms]
        List of generated conformers as ASE Atoms objects.

    Raises
    ------
    ValueError
        If RDKit fails to parse ``smiles`` or embeds fewer than ``numConfs``
        conformers.

    Notes
    -----
    Special handling is included for PF6- (hexafluorophosphate) which
    is treated as a special case.

    Each Atoms object in the returned list includes:
    - Atomic positions
    - Atomic numbers
    - SMILES string in the info dictionary
    - Connectivity information in the info dictionary
    - Formal charges when present
    - Atom map numbers in ``arrays["atom_map"]`` when present, 0 for atoms
      without one

    Atoms keep the order of the SMILES string, except in PF6- without atom map
    numbers, where phosphorus comes first. Hydrogens without an atom map number
    follow at the end; hydrogens with one, as in ``[H:2][O:1]C``, keep their
    place.

    A bracket atom has only the hydrogens it states: ``[CH3:1]`` is a methyl
    group, ``[C:1]`` a bare carbon atom. In SMARTS, ``[C:1]`` is any aliphatic
    carbon.

    Examples
    --------
    >>> from molify import smiles2conformers
    >>> import ase
    >>> frames = smiles2conformers("CCO", numConfs=3)
    >>> len(frames)
    3
    >>> all(isinstance(atoms, ase.Atoms) for atoms in frames)
    True
    >>> water = smiles2conformers("[H:3][O:1][H:2]", numConfs=1)[0]
    >>> water.arrays["atom_map"].tolist()
    [3, 1, 2]
    """
    mol = parse_smiles(smiles)
    if _is_pf6(mol) and not any(atom.GetAtomMapNum() for atom in mol.GetAtoms()):
        return [get_pf6()] * numConfs
    return embed_atoms(mol, smiles, numConfs, randomSeed, maxAttempts, useRandomCoords)
