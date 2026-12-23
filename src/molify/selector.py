import abc
import dataclasses
import typing as tp

import ase

from molify.ase2x import ase2rdkit
from molify.substructure import match_substructure


class AtomSelector(abc.ABC):
    """A choice of atoms that is defined without a structure.

    Make subclasses frozen dataclasses of plain values, so that a selection can
    be stored in a settings file.
    """

    @abc.abstractmethod
    def select(self, atoms: ase.Atoms) -> list[list[int]]:
        """Select atoms of a structure.

        Parameters
        ----------
        atoms : ase.Atoms
            Structure to select from.

        Returns
        -------
        list[list[int]]
            Groups of atom indices. Empty if nothing is selected.
        """


@dataclasses.dataclass(frozen=True)
class SMARTSSelector(AtomSelector):
    """Select the atoms that match a SMARTS pattern, one group per match.

    Parameters
    ----------
    pattern : str
        SMARTS pattern. If atoms are numbered, e.g. ``[C:1]``, only these are
        selected, in the order of their numbers.
    hydrogens : {'exclude', 'include', 'isolated'}, default='exclude'
        Hydrogen handling, see :func:`molify.match_substructure`.

    Notes
    -----
    An invalid pattern raises a ``ValueError`` in :meth:`select`, not before.

    Bonds are read from ``atoms.info['connectivity']`` if present and guessed
    from the positions otherwise, see :func:`molify.ase2rdkit`.

    A SMILES is read as SMARTS: ``O`` is any aliphatic oxygen, not water. To
    select a whole molecule, give the hydrogens of every atom, e.g. ``[OH2]``
    or ``[CH3][CH2][OH]``, and use ``hydrogens="include"``.

    Examples
    --------
    >>> from molify import SMARTSSelector, smiles2atoms
    >>> phi = SMARTSSelector("[C:1](=O)[N:2][C:3][C:4](=O)N")
    >>> phi.select(smiles2atoms("CC(=O)NC(C)C(=O)NC"))
    [[1, 3, 4, 6]]
    >>> phi.select(smiles2atoms("CC(=O)NC(C)C(=O)NC(C)C(=O)NC"))
    [[1, 3, 4, 6], [6, 8, 9, 11]]
    """

    pattern: str
    hydrogens: tp.Literal["include", "exclude", "isolated"] = "exclude"

    def select(self, atoms: ase.Atoms) -> list[list[int]]:
        matches = match_substructure(
            ase2rdkit(atoms),
            self.pattern,
            hydrogens=self.hydrogens,
            mapped_only=True,
        )
        return [list(match) for match in matches]
