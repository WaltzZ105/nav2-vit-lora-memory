"""Exercise the reporting path against an isolated Git remote."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import publish_metrics as m


class PublishMetrics(unittest.TestCase):
    def test_offline_backfill_and_idempotent_push(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            bare = root/'upstream.git'
            m.git(root,'init','--bare',str(bare))
            init = root/'init'
            init.mkdir()
            m.git(init,'init','-b','results')
            (init/'README.md').write_text('results')
            m.git(init,'add','README.md')
            m.git(init,'-c','user.name=test','-c','user.email=test@localhost','commit','-qm','init')
            m.git(init,'push',str(bare),'results')
            run = root/'run'
            run.mkdir()
            protocol = dict(limit=128,horizon=3,action_budget=220)
            (run/'schedule.json').write_text(json.dumps(dict(protocol=protocol)))
            for step,wins in [(3000,64),(6000,60)]:
                folder = run/f'eval-{step:06d}'
                folder.mkdir()
                summary = dict(trace_verified=True,enabled=True,execution_horizon=3,
                               primitive_action_budget=220,episodes=128,successes=wins,sr=wins/128,
                               spl=.1,joint=str(run/'train'/f'step-{step:06d}'/'model.pt'))
                (folder/'summary.json').write_text(json.dumps(summary))
                if step == 3000:
                    with patch.object(m,'HTTPS',str(root/'offline')),patch.object(m,'SSH',str(root/'offline')):
                        self.assertFalse(m.sync(run))
            with patch.object(m,'HTTPS',str(bare)),patch.object(m,'SSH',str(bare)):
                self.assertTrue(m.sync(run))
                rev = m.git(bare,'rev-parse','results')
                self.assertTrue(m.sync(run))
                self.assertEqual(m.git(bare,'rev-parse','results'),rev)
            state = json.loads((run/'github-metrics.json').read_text())
            page = m.git(bare,'show','results:val128-'+state['id']+'.md')
            for expected in ('64/128','60/128','**Best** 3,000','**Last** 6,000'):
                self.assertIn(expected,page)
            self.assertNotIn(str(root),page)


if __name__ == '__main__':
    unittest.main()
