import unittest

from web.export_static import rewrite_css, rewrite_html


class StaticExportTest(unittest.TestCase):
    def test_links_become_relative_and_adapter_loads_first(self):
        html = rewrite_html(
            '<link href="/styles.css"><a href="https://x.org/">x</a>'
            '<script src="/evaluation.js?v=2" defer></script><img src="/assets/a.jpg">'
        )
        self.assertIn('href="styles.css"', html)
        self.assertIn('href="https://x.org/"', html)
        self.assertIn('src="assets/a.jpg"', html)
        self.assertLess(html.index("static-api.js"), html.index("evaluation.js"))

    def test_missing_entry_script_is_reported(self):
        with self.assertRaises(ValueError):
            rewrite_html("<p>empty</p>")

    def test_font_url_becomes_relative(self):
        self.assertEqual(rewrite_css('src: url("/assets/f.woff2")'), 'src: url("assets/f.woff2")')
