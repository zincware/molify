import ase
from rdkit import Chem

from molify.utils import conformers2ase, embed_conformers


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
    An atom with six single-atom ligands, such as phosphorus in PF6-, is
    embedded as an octahedral center.

    The molecules of a SMILES such as ``CCO.O`` are lined up along x, 4 Å apart.
    Use :func:`molify.pack` for a realistic arrangement.

    Each Atoms object in the returned list includes:
    - Atomic positions
    - Atomic numbers
    - SMILES string in the info dictionary
    - Connectivity information in the info dictionary
    - Formal charges when present
    - Atom map numbers in ``arrays["atom_map"]`` when present, 0 for atoms
      without one

    Atoms keep the order of the SMILES string. Hydrogens without an atom map
    number follow at the end; hydrogens with one, as in ``[H:2][O:1]C``, keep
    their place.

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
    embed_conformers(mol, smiles, numConfs, randomSeed, maxAttempts, useRandomCoords)
    return conformers2ase(mol, smiles)
