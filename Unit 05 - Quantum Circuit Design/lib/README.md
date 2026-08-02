# lib/ -- course support code

This folder holds the tested Python that powers the notebooks. You do not need to open or
edit anything here to take the course.

- `qc_support.py` -- shared base library: the color palette, the figure infrastructure
  (`register_figure`, `render_all`, and the `images/` path), and a small kit of tested
  quantum helpers used across modules.
- `qc_support_mNN.py` -- one thin library per module `NN`. It does `from qc_support import *`
  and adds that module's own tested figures, widgets, and toy routines.

Each notebook adds this folder to its path in its setup cell and imports its own module
library as `qc` (for example, `import qc_support_m08 as qc`). The libraries are split one per
module on purpose: across modules several helpers reuse the same names with different
meanings, so a single flat library would let one module silently overwrite another's helper.
Keeping them separate here avoids that while still sharing one base kit.
