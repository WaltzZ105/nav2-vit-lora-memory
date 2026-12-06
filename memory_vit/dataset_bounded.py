"""Read NAV2 training examples stored as indexed members of per-episode tar files."""

import io
import os
import json
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

ACTION_NAMES = {0: 'STOP', 1: 'FORWARD', 2: 'LEFT', 3: 'RIGHT'}


class Nav2Dataset(Dataset):
    def __init__(self, manifest_path, processor, max_history=16, limit=None):
        with open(manifest_path) as f:
            self.items = [json.loads(line) for line in f if line.strip()]
        if limit:
            self.items = self.items[:limit]
        self.processor, self.max_history, self._handles = processor, max_history, {}

    def __len__(self):
        return len(self.items)

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_handles'] = {}
        return state

    def _read(self, item, key):
        path = item.get('labels_archive', item['archive']) if key == 'labels_ref' else item['archive']
        ref = item[key]
        size = int(ref['size'])
        for attempt in range(3):
            try:
                if path not in self._handles:
                    if len(self._handles) >= 32:
                        oldest = next(iter(self._handles))
                        self._handles.pop(oldest).close()
                    self._handles[path] = open(path, 'rb')
                fh = self._handles[path]
                fh.seek(int(ref['offset']))
                data = fh.read(size)
                if len(data) == size:
                    return data
                raise EOFError(f'truncated tar member: {path}:{ref["member"]} ({len(data)}/{size})')
            except (OSError, EOFError):
                handle = self._handles.pop(path, None)
                if handle is not None:
                    handle.close()
                if attempt == 2:
                    raise
                print(f'TAR_READ_RETRY {attempt+1} {path}:{ref["member"]}',flush=True)
                time.sleep(.2*(attempt+1))


    def _prompt(self, item):
        hist = item.get('history_action_ids', [])[-self.max_history:]
        hist_txt = ','.join(ACTION_NAMES[a][0] for a in hist) if hist else 'none'
        text = item['instruction'].strip() + ' Recent actions: ' + hist_txt + '.'
        return [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': text}]}]

    def __getitem__(self, idx):
        item = self.items[idx]
        img = Image.open(io.BytesIO(self._read(item, 'rgb_ref'))).convert('RGB')
        with np.load(io.BytesIO(self._read(item, 'labels_ref'))) as lab:
            hm = torch.from_numpy(np.asarray(lab['heatmap_target'], dtype=np.float32).copy())
            dist = torch.from_numpy(np.asarray(lab['action_class_distribution'], dtype=np.float32).copy())
            ac = torch.from_numpy(np.asarray(lab['action_class_target'], dtype=np.int64).copy())
            msk = torch.from_numpy(np.asarray(lab['action_loss_mask'], dtype=np.float32).copy())
        chat = self.processor.apply_chat_template(self._prompt(item), tokenize=False, add_generation_prompt=True)
        return {'chat': chat, 'image': img, 'hm': hm, 'dist': dist, 'ac': ac, 'msk': msk,
                'episode': item['episode'], 'node': item['node_id']}


def nav2_collate(batch, processor, inputs=None):
    if inputs is None:
        inputs = processor(images=[b['image'] for b in batch], text=[b['chat'] for b in batch],
                           padding=True, pad_to_multiple_of=int(os.environ.get('NAV2_PAD64','0')) or None,
                           return_tensors='pt')
    return {'inputs': inputs, 'hm': torch.stack([b['hm'] for b in batch]),
            'dist': torch.stack([b['dist'] for b in batch]), 'ac': torch.stack([b['ac'] for b in batch]),
            'msk': torch.stack([b['msk'] for b in batch]),
            'episodes': [b['episode'] for b in batch], 'nodes': [b['node'] for b in batch]}


def make_loader(manifest_path, processor, batch_size, workers=4, shuffle=True, limit=None):
    from torch.utils.data import DataLoader
    ds = Nav2Dataset(manifest_path, processor, limit=limit)
    g = torch.Generator().manual_seed(20261027)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      collate_fn=lambda b: nav2_collate(b, processor), generator=g,
                      drop_last=shuffle)
