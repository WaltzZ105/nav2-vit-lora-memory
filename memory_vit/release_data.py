"""Read all released states lazily and construct the same causal v2 frame timeline."""
from bisect import bisect_right
import json
from pathlib import Path
import sqlite3

import numpy as np

from common import WRITE_INTERVAL

from prepare_release import episode_key
from timeline import Timeline



class ReleaseRows:
    def __init__(self, work):
        self.work = work
        self.meta = json.loads((work/'release-index.json').read_text())
        self.root = Path(self.meta['root'])
        self.ids = np.load(work/'ids.npy', mmap_mode='r')
        self.offsets = [np.load(self.root/s['offsets'], mmap_mode='r') for s in self.meta['sources']]
        self.handles = {}
        self.db = None

    def raw(self, state):
        n = bisect_right(self.meta['starts'],state)-1
        if n not in self.handles:
            self.handles[n] = (self.root/self.meta['sources'][n]['manifest']).open('rb')
        file = self.handles[n]
        file.seek(int(self.offsets[n][state-self.meta['starts'][n]]))
        return json.loads(file.readline())

    def __getitem__(self,i):
        row = self.raw(int(self.ids[i]))
        prefix = bytes(row['prefix_actions'])
        offsets = range(0,len(prefix),3*WRITE_INTERVAL)
        if self.db is None:
            self.db = sqlite3.connect((self.work/'ancestors.sqlite').as_uri()+'?mode=ro',uri=True)
        timeline = Timeline()
        if offsets:
            params = [prefix[:k] for k in offsets]
            placeholders = ','.join('?' for _ in params)
            matches = self.db.execute(f'SELECT prefix,min(raw) FROM frames WHERE ep=? AND prefix IN ({placeholders}) GROUP BY prefix',
                                      [episode_key(row),*params])
            ancestors = dict(matches)
            for k,part in zip(offsets,params):
                if part in ancestors:
                    timeline.append(k//3,ancestors[part])
        row['past'] = [(raw,len(prefix)//3-tick) for tick,raw in timeline.entries()]
        return row

    def __len__(self):
        return len(self.ids)
