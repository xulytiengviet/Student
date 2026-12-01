import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent
class ContractTests(unittest.TestCase):
    def test_identity_and_budget(self):
        c = json.loads((ROOT / 'vtlp-contract.json').read_text())
        m = c['checkpoint']
        self.assertEqual(c['identity']['full_name'], 'Vietnamese Tiny Language Processor')
        self.assertEqual(m['status'], 'research')
        self.assertLess(m['parameters'], c['constraints']['max_parameters_exclusive'])
        self.assertEqual(m['context_tokens'], 256)
        self.assertEqual(m['core_symbols'] + m['byte_ids'] + m['control_ids'], m['vocab_size'])
        for name in c['evidence']:
            self.assertTrue((ROOT / name).is_file())
        pilot = json.loads((ROOT / c['evidence'][0]).read_text())
        self.assertEqual(pilot['parameters'], m['parameters'])
        self.assertEqual(pilot['trit_payload_bytes'], m['trit_hybrid_payload_bytes'])
    def test_docs(self):
        html = (ROOT / 'index.html').read_text()
        for filename in ('index.html', 'README.md', 'MODEL_CARD.md', 'VISION.md'):
            self.assertIn('Vietnamese Tiny Language Processor', (ROOT / filename).read_text().replace('<br><em>', ' ').replace('</em>', ''))
        for anchor in ('vision', 'architecture', 'benchmark', 'applications', 'ecosystem', 'studio', 'usage', 'roadmap'):
            self.assertIn(f'id="{anchor}"', html)
        self.assertIn('vtlp-contract.json', html)
if __name__ == '__main__':
    unittest.main()
