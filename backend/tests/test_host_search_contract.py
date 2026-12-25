"""Host catches stale API checkouts before starting ES and GPU services."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.kaggle_host import validate_search_contract
from src.api.routers.plans import RealTools


class HostSearchContractTests(unittest.TestCase):
    def test_current_checkout_has_api_and_runtime_skill(self):
        backend = Path(__file__).resolve().parents[1]
        contract = validate_search_contract(backend)
        self.assertIn('asr', contract['modes'])
        self.assertNotIn('shot', contract['modes'])
        self.assertTrue(Path(contract['skill']).is_file())

    def test_stale_agent_schema_is_rejected(self):
        specs = RealTools.specs()
        branches = specs[1]['inputSchema']['$defs']['SearchPlan']['oneOf']
        branches[:] = [b for b in branches if b['properties']['mode']['const'] != 'asr']
        with patch.object(RealTools, 'specs', return_value=specs):
            with self.assertRaisesRegex(RuntimeError, 'update REPO_REF'):
                validate_search_contract(Path(__file__).resolve().parents[1])

    def test_missing_or_empty_skill_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            backend = Path(tmp) / 'backend'
            with self.assertRaisesRegex(RuntimeError, 'Missing runtime planner skill'):
                validate_search_contract(backend)
            skill = Path(tmp) / '.agents/skills/video-agentic-search/SKILL.md'
            skill.parent.mkdir(parents=True)
            skill.write_text('  ', encoding='utf-8')
            with self.assertRaisesRegex(RuntimeError, 'Missing runtime planner skill'):
                validate_search_contract(backend)
