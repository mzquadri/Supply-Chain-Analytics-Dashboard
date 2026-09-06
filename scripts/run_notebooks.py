"""Execute every notebook and fail if one raises.

    python scripts/run_notebooks.py            # execute, discard the outputs
    python scripts/run_notebooks.py --save     # execute and write outputs back

Notebooks are committed without outputs, so a broken one is invisible until
somebody opens it. This runs them the way a reader would and exits non-zero on
the first exception, which makes them part of the build rather than
documentation that may or may not still work.

The previous notebooks in this repository defined their own data generator with
a different column layout from `src/`, so nothing in them exercised the code
they claimed to demonstrate. The replacements import from `src` and would fail
here if a module they use changed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true",
                        help="write executed outputs back into the notebook")
    parser.add_argument("--timeout", type=int, default=900)
    arguments = parser.parse_args()

    try:
        import nbformat
        from nbclient import NotebookClient
    except ImportError:
        print("  nbclient is not installed; skipping notebook execution")
        return 0

    found = sorted(NOTEBOOKS.glob("*.ipynb"))
    if not found:
        raise SystemExit("  no notebooks found")

    for path in found:
        notebook = nbformat.read(path, as_version=4)
        client = NotebookClient(notebook, timeout=arguments.timeout,
                                kernel_name="python3",
                                resources={"metadata": {"path": str(NOTEBOOKS)}})
        try:
            client.execute()
        except Exception as error:
            print(f"  {path.name} failed: {type(error).__name__}: {error}")
            return 1
        cells = sum(1 for cell in notebook.cells if cell.cell_type == "code")
        print(f"  {path.name}: {cells} code cells executed")
        if arguments.save:
            nbformat.write(notebook, path)

    print(f"  {len(found)} notebooks ran without error")
    return 0


if __name__ == "__main__":
    sys.exit(main())
