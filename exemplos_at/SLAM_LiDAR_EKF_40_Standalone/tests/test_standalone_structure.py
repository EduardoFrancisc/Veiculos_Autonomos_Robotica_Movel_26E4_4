from pathlib import Path
import ast
import unittest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"

class TestStandaloneExamples(unittest.TestCase):
    def test_40_scripts_exist_and_parse(self):
        scripts = sorted(EXAMPLES.glob("*.py"))
        self.assertEqual(len(scripts), 40)
        for path in scripts:
            source = path.read_text(encoding="utf-8")
            ast.parse(source)
            self.assertNotIn("from common import", source)
            self.assertNotIn("from slam_lab", source)
            self.assertNotIn("__import__(\"slam_lab", source)

if __name__ == "__main__":
    unittest.main()
