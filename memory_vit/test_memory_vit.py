"""CPU regression checks for branch causality, live visual adapters and best-SR selection."""
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from common import write_json
from joint import JointPolicy, install_visual
from memory import VISION_DIM, lora
from prepare_release import episode_key
from release_data import ReleaseRows
from run import publish_checkpoints


class Vision(nn.Module):
    spatial_merge_size = 1

    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Linear(2,2)
        block = nn.Module()
        block.attn = nn.ModuleDict({key:nn.Linear(2,2) for key in ('qkv','proj')})
        block.mlp = nn.ModuleDict({key:nn.Linear(2,2) for key in ('linear_fc1','linear_fc2')})
        self.blocks = nn.ModuleList([block])
        self.merge = nn.Linear(2,VISION_DIM)

    def forward(self, pixels, grid_thw):
        from types import SimpleNamespace
        x = self.patch_embed.proj(pixels)
        for layer in self.blocks[0].attn.values():
            x = layer(x)
        for layer in self.blocks[0].mlp.values():
            x = layer(x)
        return SimpleNamespace(pooler_output=self.merge(x))


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = Vision()
        self.language_model = nn.Identity()

    def forward(self, pixel_values, image_grid_thw, use_cache=False, **unused):
        from types import SimpleNamespace
        out = self.visual(pixel_values,grid_thw=image_grid_thw)
        return SimpleNamespace(last_hidden_state=out.pooler_output.unsqueeze(0))


class Check(unittest.TestCase):
    def test_causal_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            offsets = []
            prefixes = [[],[1]*6,[2]*6,[1]*12,[1]*18]
            with (root/'rows').open('wb') as f:
                for prefix in prefixes:
                    offsets.append(f.tell())
                    row = dict(archive='a',scene='s',episode='e',instruction='left',prefix_actions=prefix)
                    f.write((json.dumps(row)+'\n').encode())
            np.save(root/'ids.npy',np.arange(5))
            np.save(root/'offsets.npy',offsets)
            write_json(root/'release-index.json',dict(root=tmp,starts=[0,5],sources=[dict(manifest='rows',offsets='offsets.npy')]))
            with sqlite3.connect(root/'ancestors.sqlite') as db:
                db.execute('CREATE TABLE frames(ep BLOB,prefix BLOB,raw INTEGER)')
                db.executemany('INSERT INTO frames VALUES(?,?,?)',[(episode_key(row),bytes(p),i) for i,p in enumerate(prefixes)])
            rows = ReleaseRows(root)
            self.assertEqual(rows[4]['past'],[(0,6),(1,4),(3,2)])
            self.assertEqual(rows[2]['past'],[(0,2)])
            self.assertEqual(rows[0]['past'],[])
            rows.db.close()
            for f in rows.handles.values():
                f.close()

    def test_live_history_and_adapter_roundtrip(self):
        base = nn.Module()
        base.backbone = nn.Module()
        vision = base.backbone.visual = Vision().requires_grad_(False)
        # Isolate the production history encoding path from the large navigation decoder.
        policy = JointPolicy.__new__(JointPolicy)
        nn.Module.__init__(policy)
        policy.base = base
        self.assertEqual(len(install_visual(vision)),4)
        grid = torch.tensor([[1,2,2]])
        pixels = torch.randn(4,2)
        opt = torch.optim.AdamW([p for p in vision.parameters() if p.requires_grad],lr=.01)
        before, = policy.history_patches(pixels,grid)
        before.float().square().mean().backward()
        self.assertGreater(float(vision.blocks[0].attn.qkv.lora_B.grad.norm()),0)
        self.assertIsNone(vision.patch_embed.proj.weight.grad)
        opt.step()
        after, = policy.history_patches(pixels,grid)
        self.assertFalse(torch.equal(before,after))
        saved = {k:v.clone() for k,v in lora.adapter_state(base).items()}
        with torch.no_grad():
            vision.blocks[0].attn.qkv.lora_B.zero_()
        lora.load_adapter(base,saved)
        restored, = policy.history_patches(pixels,grid)
        torch.testing.assert_close(after,restored)

    def test_train_and_rollout_use_same_visual_features(self):
        from memory import Policy
        from torch.utils.checkpoint import checkpoint
        base = nn.Module()
        base.backbone = Backbone().requires_grad_(False)
        base.input_projection = nn.Identity()
        install_visual(base.backbone.visual)
        policy = JointPolicy.__new__(JointPolicy)
        nn.Module.__init__(policy)
        policy.base = base
        # Nonzero adapter deltas expose accidental use of base-only visual features.
        with torch.no_grad():
            for name, param in base.backbone.visual.named_parameters():
                if name.endswith('lora_B'):
                    param.fill_(.1)
        grid = torch.tensor([[1,2,2]])
        pixels = torch.randn(4,2)
        history, = checkpoint(policy.history_patches,pixels,grid,use_reentrant=False)
        _, pictured = Policy.encode(policy,dict(pixel_values=pixels,image_grid_thw=grid),write=True)
        live, width = pictured[0]
        torch.testing.assert_close(history,live,rtol=0,atol=0)
        self.assertEqual(width,1)
        history.float().sum().backward()
        self.assertGreater(float(base.backbone.visual.blocks[0].attn.proj.lora_B.grad.norm()),0)

    def test_best_sr(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for step,sr in [(3,.25),(5,.5),(10,.25),(12,.5)]:
                checkpoint = root/f'{step}.pt'
                checkpoint.touch()
                publish_checkpoints(root,step,dict(sr=sr,spl=.2),checkpoint,{'limit':128})
            # Repeat an older milestone, as the controller does on resume.
            (root/'best.pt').unlink()
            publish_checkpoints(root,3,dict(sr=.25,spl=.2),root/'3.pt',{'limit':128})
            for name, step in [('best',5),('last',12)]:
                self.assertEqual(json.loads((root/f'{name}.json').read_text())['step'],step)
                self.assertEqual((root/f'{name}.pt').resolve(), (root/f'{step}.pt').resolve())


if __name__ == '__main__':
    unittest.main()
