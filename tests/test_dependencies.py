"""Keep direct Python/notebook imports explicit in requirements.txt."""
import ast
import json
from pathlib import Path
import re
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
DISTRIBUTIONS = {
    'IPython': 'ipython', 'joblib': 'joblib', 'mapie': 'mapie',
    'matplotlib': 'matplotlib', 'nbclient': 'nbclient', 'nbconvert': 'nbconvert',
    'nbformat': 'nbformat', 'numpy': 'numpy', 'pandas': 'pandas',
    'scipy': 'scipy', 'sklearn': 'scikit-learn', 'threadpoolctl': 'threadpoolctl',
}


def normalize(name):
    return re.sub(r'[-_.]+', '-', name).lower()


class DependencyTests(unittest.TestCase):
    def test_direct_imports_are_declared(self):
        declared = set()
        for line in (ROOT / 'requirements.txt').read_text().splitlines():
            match = re.match(r'^([A-Za-z0-9][A-Za-z0-9_.-]*)', line.strip())
            if match:
                declared.add(normalize(match.group(1)))
        paths = list(ROOT.glob('*.py'))
        paths += list((ROOT / 'scripts').rglob('*.py'))
        paths += list((ROOT / 'tests').rglob('*.py'))
        sources = [(path, path.read_text(encoding='utf-8')) for path in paths]
        for path in ROOT.glob('*.ipynb'):
            if not path.stat().st_size:
                continue  # Existing empty exploratory notebook placeholder.
            notebook = json.loads(path.read_text(encoding='utf-8'))
            sources += [(path, ''.join(cell['source'])) for cell in notebook['cells']
                        if cell['cell_type'] == 'code']
        local = {path.stem for path in ROOT.glob('*.py')} | {'scripts', 'tests'}
        for path, source in sources:
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                    modules = [node.module]
                else:
                    continue
                for module in modules:
                    root = module.split('.')[0]
                    if root in sys.stdlib_module_names or root in local:
                        continue
                    with self.subTest(file=str(path.relative_to(ROOT)), module=root):
                        self.assertIn(root, DISTRIBUTIONS,
                                      'Add the import-to-distribution mapping')
                        self.assertIn(normalize(DISTRIBUTIONS[root]), declared,
                                      'Declare direct imports, even if installed transitively')


if __name__ == '__main__':
    unittest.main()
