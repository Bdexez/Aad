"""Garde-fous d'ingénierie logicielle : compatibilité Python 3.10+ et zéro dépendance tierce."""

from __future__ import annotations

import ast
import importlib
import pathlib
import sys
import unittest

COLLECTOR_DIR = pathlib.Path(__file__).resolve().parent.parent / "collector"
OPTIONAL_DEPS = frozenset({"pynvml"})


class CodeQualityGuardTest(unittest.TestCase):
    def test_all_collector_modules_parse_under_python_3_10_syntax(self):
        py_files = sorted(COLLECTOR_DIR.rglob("*.py"))
        self.assertGreater(len(py_files), 10)
        for path in py_files:
            with self.subTest(file=path.relative_to(COLLECTOR_DIR.parent)):
                source = path.read_text(encoding="utf-8")
                ast.parse(source, filename=str(path), feature_version=(3, 10))

    def test_collector_imports_only_stdlib_at_top_level(self):
        stdlib = sys.stdlib_module_names | {"collector"}
        for path in sorted(COLLECTOR_DIR.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0]
                        self.assertIn(root, stdlib, f"dépendance non-stdlib {root!r} dans {path}")
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    root = node.module.split(".")[0]
                    self.assertIn(root, stdlib | OPTIONAL_DEPS, f"dépendance non-stdlib {root!r} dans {path}")

    def test_pyproject_declares_zero_required_dependencies(self):
        pyproject = COLLECTOR_DIR.parent / "pyproject.toml"
        self.assertTrue(pyproject.is_file())
        if sys.version_info >= (3, 11):
            import tomllib

            data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
            self.assertEqual(data["project"]["dependencies"], [])
            self.assertEqual(data["project"]["scripts"]["aad"], "collector.__main__:main")

    def test_all_collector_modules_import_cleanly_without_circular_errors(self):
        for path in sorted(COLLECTOR_DIR.rglob("*.py")):
            if path.name.startswith("__"):
                continue
            rel = path.relative_to(COLLECTOR_DIR.parent).with_suffix("")
            mod_name = ".".join(rel.parts)
            with self.subTest(module=mod_name):
                mod = importlib.import_module(mod_name)
                self.assertIsNotNone(mod)


if __name__ == "__main__":
    unittest.main()
