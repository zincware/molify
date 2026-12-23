[![zincware](https://img.shields.io/badge/Powered%20by-zincware-darkcyan)](https://github.com/zincware)
[![codecov](https://codecov.io/gh/zincware/molify/graph/badge.svg?token=Q0VIN03185)](https://codecov.io/gh/zincware/molify)
[![PyPI version](https://badge.fury.io/py/molify.svg)](https://badge.fury.io/py/molify)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.15423477.svg)](https://doi.org/10.5281/zenodo.15423477)
[![Docs](https://github.com/zincware/molify/actions/workflows/pages.yaml/badge.svg)](https://zincware.github.io/molify/)
[![status](https://joss.theoj.org/papers/4c1ec2a0b66ed6baaf3fe93066696d5f/status.svg)](https://joss.theoj.org/papers/4c1ec2a0b66ed6baaf3fe93066696d5f)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/zincware/molify)

# molify - Molecular Structure Interface with RDKit, ASE, Packmol and NetworkX

Installation via `pip install molify`. For more information please visit the
[documentation](https://zincware.github.io/molify/).

A common use case is to create 3D structures from SMILES strings. This can be
achieved using the `molify.rdkit2ase` function.

```py
import ase
from rdkit import Chem
from molify import rdkit2ase, ase2rdkit

mol = Chem.MolFromSmiles("O")
atoms: ase.Atoms = rdkit2ase(mol)
mol = ase2rdkit(atoms)
```

Because this is such a common use case, there is a convenience function
`molify.smiles2atoms` that combines the two steps.

```py
import ase
from molify import smiles2atoms

atoms: ase.Atoms = smiles2atoms("O")

print(atoms)
>>> Atoms(symbols='OH2', pbc=False)
```

## Reactions

`molify.reaction2atoms` reads a reaction SMILES with atom map numbers and returns reactants and products with the same atom order.
The two structures are not aligned.

```py
from molify import reaction2atoms

keto, enol = reaction2atoms("[H:4][CH2:1][CH:2]=[O:3]>>[CH2:1]=[CH:2][O:3][H:4]")
```

## Command Line Interface

Commands mirror the molify functions and write to standard output. `--format`
takes any ASE format name or extension, defaulting to extxyz.

```bash
molify smiles2atoms CCO > etoh.xyz
```

## Packmol Interface

Given the molecular units, you can build periodic boxes with a given density
using the `molify.pack` function.

The `molify` package ships with an installation of
[packmol](https://github.com/m3g/packmol). If you like packmol, give it a star
on GitHub!

```py
from molify import pack, smiles2conformers

water = smiles2conformers("O", 2)
ethanol = smiles2conformers("CCO", 5)
density = 1000  # kg/m^3
box = pack([water, ethanol], [7, 5], density)
print(box)
>>> Atoms(symbols='C10H44O12', pbc=True, cell=[8.4, 8.4, 8.4])
```

## Selecting Atoms

`molify.SMARTSSelector` describes a choice of atoms without needing a structure.
Apply it to any structure to get one group of indices per match.

```py
from molify import SMARTSSelector

water = SMARTSSelector("[OH2]", hydrogens="include")
print(water.select(box)[:2])
>>> [[0, 1, 2], [3, 4, 5]]
```

Many additional features are described in the
[documentation](https://zincware.github.io/rdkit2ase/).
