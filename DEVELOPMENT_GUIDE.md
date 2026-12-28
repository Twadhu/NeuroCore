# Development guide

1. Download frozen [Studio release](https://github.com/Twadhu/PulseTech/releases/tag/studio2-umil-competition-20261228). Check SHA-256. Extract to a new path; never overwrite Studio 1/2 or frozen UMIL.
2. Archive-only setup requires installed Python 3.10+; on Windows use supplied Setup/Start. On Linux run from extracted directory `python -B -m studio.app_umil --port 8767`. Keep data in isolated directory. Replay works without scientific packages.
3. Optional live: 64-bit Python 3.12 with exact NumPy 2.5.3, SciPy 1.18.1, Numba 0.68.1, llvmlite 0.50.0. Use [offline wheelhouse](https://github.com/Twadhu/PulseTech/releases/tag/studio2-umil-offline-wheels-20261228) only on compatible Windows Python. Python installer is not included.
4. Run `python -B -m unittest discover -s tests -p "test*.py"`. Original UMIL tests require separate pinned dev dependencies; no benchmark sweeps for routine development.
5. Compare `research/UMIL_SOURCE_MANIFEST.json`, `SHA256SUMS.txt`, `SHA256SUMS_UMIL.txt`; never edit original results. Archive scope and live simulated job scope are distinct.
6. Create a new engineering branch from the verified release, review diff before any merge. For an adapter change, use separate file/patch; run both baseline and improved tests. Never merge research archives automatically. Use request/response contract, bounded worker timeout, authority NONE, and failure status without fabricated statements.
7. Rollback by discarding the separate extraction and using the verified release ZIP. Never reset shared history or delete historical branches. Do not modify NeuroSafe or SafetyGate.
