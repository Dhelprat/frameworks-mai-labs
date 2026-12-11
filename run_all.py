import argparse
import os
from pathlib import Path
import tempfile

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parent
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'mai-labs-mpl'))
os.environ.setdefault('IPYTHONDIR', str(Path(tempfile.gettempdir()) / 'mai-labs-ipython'))
os.environ.setdefault('JUPYTER_RUNTIME_DIR', str(Path(tempfile.gettempdir()) / 'mai-labs-jupyter'))
for key in ['MPLCONFIGDIR', 'IPYTHONDIR', 'JUPYTER_RUNTIME_DIR']:
    Path(os.environ[key]).mkdir(parents=True, exist_ok=True)


def execute(name):
    path = ROOT / name
    notebook = nbformat.read(path, as_version=4)
    print('Выполнение', name, flush=True)
    client = NotebookClient(notebook, timeout=1200, kernel_name='python3',
                            resources={'metadata': {'path': str(ROOT)}})
    client.execute()
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    print('Успешно', name, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('notebooks', nargs='*')
    arguments = parser.parse_args()
    names = arguments.notebooks or [path.name for path in sorted(ROOT.glob('lab*.ipynb'))] + ['summary.ipynb']
    for name in names:
        execute(name)
