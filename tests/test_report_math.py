"""Ensure Markdown export preserves the TeX consumed by Jupyter/MathJax."""
from html import unescape
from pathlib import Path
import re
import unittest

import nbformat
from nbconvert import HTMLExporter


class ReportMathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = (Path(__file__).resolve().parents[1] / 'THEORY.md').read_text()
        notebook = nbformat.v4.new_notebook(
            cells=[nbformat.v4.new_markdown_cell(cls.source)])
        cls.html, _ = HTMLExporter().from_notebook_node(notebook)

    def test_jupyter_math_delimiters(self):
        for legacy in (r'\(', r'\)', r'\[', r'\]'):
            self.assertNotIn(legacy, self.source)
        self.assertEqual(self.source.count('$$'), 12)
        self.assertEqual(self.source.count(r'\begin{aligned}'), 6)
        self.assertEqual(self.source.count(r'\end{aligned}'), 6)

    def test_all_equations_survive_html_markdown_export(self):
        equations = re.findall(r'\$\$.*?\$\$|(?<!\$)\$(?!\$)[^\n$]+\$(?!\$)',
                               self.source, flags=re.DOTALL)
        self.assertGreater(len(equations), 30)
        html = unescape(self.html)
        for equation in equations:
            with self.subTest(equation=equation[:100]):
                self.assertIn(equation, html)
        # An HTML math renderer is already included; no Python LaTeX package needed.
        self.assertRegex(self.html, r'<script[^>]+src="https://[^"]*mathjax[^"]*"')


if __name__ == '__main__':
    unittest.main()
