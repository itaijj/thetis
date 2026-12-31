"""Check agenda destinations survive notebook-to-HTML export."""
from html.parser import HTMLParser
import re
import unittest

import nbformat
from nbconvert import HTMLExporter

from scripts.build_report import add_agenda


class NavigationParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.destinations = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if 'id' in attrs:
            self.ids.append(attrs['id'])
        if tag == 'a' and attrs.get('href', '').startswith('#report-'):
            self.destinations.append(attrs['href'][1:])


class ReportNavigationTests(unittest.TestCase):
    def test_linked_titles_and_unique_html_destinations(self):
        notebook = nbformat.v4.new_notebook(cells=[
            nbformat.v4.new_markdown_cell('# Report'),
            nbformat.v4.new_markdown_cell('## 1. Data\n\n### Missing values'),
            nbformat.v4.new_code_cell("text = '## Not a section'"),
            nbformat.v4.new_markdown_cell('## 2. Results\n\n```python\n## Not a section\n```'),
            nbformat.v4.new_markdown_cell('## 2. Results'),
            nbformat.v4.new_markdown_cell('## Appendix A. Optional theory'),
        ])
        add_agenda(notebook)
        agenda = notebook.cells[1].source
        self.assertIn('[1. Data](#report-1-data)', agenda)
        self.assertIn('  - [Missing values](#report-missing-values)', agenda)
        self.assertIn('[2. Results](#report-2-results-2)', agenda)
        self.assertNotIn('Not a section', agenda)
        links = re.findall(r'\]\(#(report-[^)]+)\)', agenda)
        self.assertEqual(len(links), 5)
        html, _ = HTMLExporter().from_notebook_node(notebook)
        parsed = NavigationParser()
        parsed.feed(html)
        self.assertEqual(parsed.destinations, links)
        for target in links:
            self.assertEqual(parsed.ids.count(target), 1, target)


if __name__ == '__main__':
    unittest.main()
