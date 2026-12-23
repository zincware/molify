from collections import Counter

import ase
from rdkit import Chem
from rdkit.Chem import rdChemReactions
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from molify.smiles2x import parse_smiles
from molify.utils import conformers2ase, embed_conformers


def _parse_reaction(reaction: str) -> tuple[str, str]:
    """Return the SMILES of the reactants and of the products."""
    parsed = rdChemReactions.ReactionFromSmarts(reaction, useSmiles=True)
    if parsed.GetNumAgentTemplates():
        raise ValueError(f"agents are not supported, remove them from {reaction!r}")
    reactants, products = (
        ".".join(Chem.MolToSmiles(mol, canonical=False) for mol in mols)
        for mols in (parsed.GetReactants(), parsed.GetProducts())
    )
    if not reactants or not products:
        raise ValueError(f"reactants or products are missing in {reaction!r}")
    return reactants, products


def _neighbor_number(atom: Chem.Atom) -> int:
    return max((n.GetAtomMapNum() for n in atom.GetNeighbors()), default=0)


def _sort_atoms(mol: Chem.Mol, smiles: str) -> Chem.Mol:
    """Sort numbered atoms by number, then the other hydrogens by their neighbor."""
    counts = Counter(atom.GetAtomMapNum() for atom in mol.GetAtoms())
    repeated = sorted(n for n, count in counts.items() if n and count > 1)
    if repeated:
        raise ValueError(
            f"atom map numbers {repeated} occur more than once in {smiles!r}"
        )
    for atom in mol.GetAtoms():
        if atom.GetAtomMapNum():
            continue
        if atom.GetAtomicNum() != 1 or not _neighbor_number(atom):
            raise ValueError(
                f"an atom {atom.GetSymbol()} in {smiles!r} needs an atom map number; "
                "only a hydrogen bonded to a numbered atom can go without"
            )

    order = sorted(
        mol.GetAtoms(),
        key=lambda atom: (
            atom.GetAtomMapNum() == 0,
            atom.GetAtomMapNum() or _neighbor_number(atom),
        ),
    )
    return Chem.RenumberAtoms(mol, [atom.GetIdx() for atom in order])


def _check_same_atoms(*mols: Chem.Mol) -> None:
    """Raise a ValueError unless both sorted molecules hold the same atoms."""
    before, after = (Counter(a.GetSymbol() for a in m.GetAtoms()) for m in mols)
    if before != after:
        formulas = " and ".join(CalcMolFormula(mol) for mol in mols)
        raise ValueError(
            f"reactants and products do not hold the same atoms: {formulas}"
        )

    before, after = (
        {(a.GetAtomMapNum(), a.GetSymbol()) for a in m.GetAtoms() if a.GetAtomMapNum()}
        for m in mols
    )
    if before != after:
        labels = ", ".join(f"[{s}:{n}]" for n, s in sorted(before ^ after))
        raise ValueError(f"{labels} found on only one side of the reaction")

    before, after = (
        Counter(_neighbor_number(a) for a in m.GetAtoms() if not a.GetAtomMapNum())
        for m in mols
    )
    changed = sorted(n for n in before | after if before[n] != after[n])
    if changed:
        raise ValueError(
            f"the number of hydrogens on atoms {changed} changes in the reaction; "
            "give each hydrogen that moves an atom map number on both sides, as in "
            "'[H:4][CH2:1]'"
        )


def reaction2atoms(
    reaction: str,
    seed: int = 42,
    useRandomCoords: bool = False,  # noqa N803
) -> tuple[ase.Atoms, ase.Atoms]:
    """Convert a reaction SMILES to reactants and products in one atom order.

    Atom ``i`` of the reactants is atom ``i`` of the products. Atoms with an
    atom map number come first, sorted by number. The other hydrogens follow,
    sorted by the atom they are bonded to.

    Parameters
    ----------
    reaction : str
        Reaction SMILES ``reactants>>products``. Every atom needs an atom map
        number, except hydrogens that stay bonded to the same atom.
    seed : int, optional
        Random seed for conformer generation (default is 42).
    useRandomCoords : bool, optional
        Start the embedding from random coordinates, see
        :func:`molify.smiles2atoms` (default is False).

    Returns
    -------
    tuple[ase.Atoms, ase.Atoms]
        Reactants and products, each as :func:`molify.smiles2atoms` returns
        them.

    Raises
    ------
    ValueError
        If ``reaction`` is not of the form ``reactants>>products``, an atom map
        number is missing or repeated, the two sides do not hold the same
        atoms, a hydrogen without a number changes the atom it is bonded to, or
        RDKit fails to parse or embed one side.

    Notes
    -----
    The two structures are embedded separately and not aligned. Before
    interpolating between them:

    - Align the structures. Molecules on the same side can overlap.
    - Check hydrogens without a number that share an atom. Which one comes
      first is arbitrary, so two of them can be swapped between the sides.

    Examples
    --------
    >>> from molify import reaction2atoms
    >>> keto, enol = reaction2atoms(
    ...     "[H:4][CH2:1][CH:2]=[O:3]>>[CH2:1]=[CH:2][O:3][H:4]"
    ... )
    >>> str(keto.symbols), str(enol.symbols)
    ('C2OH4', 'C2OH4')
    """
    sides = _parse_reaction(reaction)
    mols = [_sort_atoms(parse_smiles(smiles), smiles) for smiles in sides]
    _check_same_atoms(*mols)
    for mol, smiles in zip(mols, sides, strict=True):
        embed_conformers(mol, smiles, 1, seed, 1000, useRandomCoords)
    reactant, product = (
        conformers2ase(mol, smiles)[0] for mol, smiles in zip(mols, sides, strict=True)
    )
    return reactant, product
