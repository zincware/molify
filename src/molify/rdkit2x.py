import ase
import networkx as nx
from rdkit import Chem

from molify.constants import EdgeAttr, NodeAttr
from molify.utils import conformers2ase, embed_conformers


def rdkit2ase(
    mol: Chem.Mol,
    seed: int = 42,
    useRandomCoords: bool = False,  # noqa N803
) -> ase.Atoms:
    """Convert an RDKit molecule to an ASE Atoms object.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        RDKit molecule to convert
    seed : int, optional
        Random seed for conformer generation (default is 42)
    useRandomCoords : bool, optional
        Start the embedding from random coordinates instead of the eigenvectors
        of the distance matrix (default is False). Long chains, such as
        n-alkanes from about C56 on, often embed only this way.

    Returns
    -------
    ase.Atoms
        ASE Atoms object with:
        - Atomic positions from conformer coordinates
        - Atomic numbers from molecular structure
        - Connectivity information in atoms.info
        - Formal charges if present
        - Atom map numbers in ``atoms.arrays["atom_map"]`` if present, 0 for
          atoms without one
        - SMILES string in atoms.info

    Raises
    ------
    ValueError
        If RDKit fails to embed ``mol``.

    Notes
    -----
    Separate molecules in ``mol`` are lined up along x, 4 Å apart. Use
    :func:`molify.pack` for a realistic arrangement.

    Examples
    --------
    >>> from rdkit import Chem
    >>> from molify import rdkit2ase
    >>> mol = Chem.MolFromSmiles('CCO')
    >>> atoms = rdkit2ase(mol)
    >>> len(atoms)
    9
    """
    if mol.GetNumAtoms() == 0:
        return ase.Atoms()

    smiles = Chem.MolToSmiles(mol)
    mol = Chem.AddHs(mol)
    embed_conformers(mol, smiles, 1, seed, 0, useRandomCoords)
    atoms = conformers2ase(mol, smiles)[0]

    if all(atom.HasProp(NodeAttr.ORIGINAL_INDEX) for atom in mol.GetAtoms()):
        atoms.info[NodeAttr.ORIGINAL_INDEX] = [
            atom.GetIntProp(NodeAttr.ORIGINAL_INDEX) for atom in mol.GetAtoms()
        ]

    return atoms


def rdkit2networkx(mol: Chem.Mol) -> nx.Graph:
    """Convert an RDKit molecule to a NetworkX graph.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        RDKit molecule object to be converted

    Returns
    -------
    networkx.Graph
        Undirected graph representing the molecule where:

        Nodes contain:
            * atomic_number (int): Atomic number
            * original_index (int): RDKit atom index
            * charge (int): Formal charge
            * atom_map (int): Atom map number, 0 for atoms without one. Only
              set if ``mol`` has atom map numbers
        Edges contain:
            * bond_order (float): Bond order (1.0, 1.5, 2.0, or 3.0)

    Notes
    -----
    Bond orders are converted as follows:
        * SINGLE -> 1.0
        * DOUBLE -> 2.0
        * TRIPLE -> 3.0
        * AROMATIC -> 1.5

    Examples
    --------
    >>> from rdkit import Chem
    >>> from molify import rdkit2networkx
    >>> mol = Chem.MolFromSmiles('C=O')
    >>> graph = rdkit2networkx(mol)
    >>> len(graph.nodes)
    4
    >>> len(graph.edges)
    3
    """
    mol = Chem.AddHs(mol)
    graph = nx.Graph()
    has_atom_map = any(atom.GetAtomMapNum() for atom in mol.GetAtoms())
    for atom in mol.GetAtoms():
        original_index = (
            atom.GetIntProp(NodeAttr.ORIGINAL_INDEX)
            if atom.HasProp(NodeAttr.ORIGINAL_INDEX)
            else atom.GetIdx()
        )
        graph.add_node(
            atom.GetIdx(),
            **{
                NodeAttr.ATOMIC_NUMBER: atom.GetAtomicNum(),
                NodeAttr.ORIGINAL_INDEX: original_index,
                NodeAttr.CHARGE: atom.GetFormalCharge(),
            },
        )
        if has_atom_map:
            graph.nodes[atom.GetIdx()][NodeAttr.ATOM_MAP] = atom.GetAtomMapNum()

    for bond in mol.GetBonds():
        bond_type = bond.GetBondType()
        bond_order = 0
        if bond_type == Chem.BondType.SINGLE:
            bond_order = 1
        elif bond_type == Chem.BondType.DOUBLE:
            bond_order = 2
        elif bond_type == Chem.BondType.TRIPLE:
            bond_order = 3
        elif bond_type == Chem.BondType.AROMATIC:
            bond_order = 1.5

        graph.add_edge(
            bond.GetBeginAtomIdx(),
            bond.GetEndAtomIdx(),
            **{EdgeAttr.BOND_ORDER: bond_order},
        )
    return graph
