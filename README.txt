+------------------------------------------------------------------------------+
| coulombcrystal: Python package to work with Coulomb crystals                 |
|                                                                              |
| Author of this file: Simon Euchner                                           |
+------------------------------------------------------------------------------+


Description.

    This is a Python package to work with Coulomb crystals, i.e., crystals that
form when charged particles are placed in the same attractive potential, due to
the long-ranged Coulomb interaction. The provided software allows to easily
compute equilibrium positions and crystal eigenmodes numerically. It further
provides simple tools to visualise the crystal itself, as well as its different
collective motional modes. Finally, a child class is provided, tailored to work
with trapped-ion Coulomb crystals.


Dependencies.

 > scipy
 > numpy
 > matplotlib


Documentation.

    All documentation is built directly into the library. You can access it by
calling Python's 'help()' method on any object or function.


Installation.

    To install the package locally, navigate to the project directory and use
pip. Since the package uses a src-layout, it is recommended to install it
from the local directory by including the '.' (dot):

    cd coulombcrystal
    pip install .

    To modify the source code, it is recommended to use editable mode:

    pip install -e .
