"""``cps_window``: the native student window for the QuAM education lab (PySide6).

Nothing outside this package imports it, so the research core never depends on Qt.
Run it with ``python -m cps_window``. Modules without Qt (client, engine, progress) are
importable and testable on their own.
"""

__version__ = "2.2.2-student"   # the window's release; the engine (cps_engine.__version__) is versioned separately
