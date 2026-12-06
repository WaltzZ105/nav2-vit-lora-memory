"""Load current RGB and strictly causal history from the pinned HF release."""
import io
import json

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from common import ShardReader
from dataset_bounded import ACTION_NAMES, nav2_collate
from release_data import ReleaseRows


class MemoryDataset(Dataset):
    def __init__(self, work, processor):
        self.rows = ReleaseRows(work)
        self.processor = processor
        self.reader = None
        self.instructions = np.load(work/'instructions.npy', mmap_mode='r')
        texts = json.loads((work/'instructions.json').read_text())
        self.text_ids = {text: i for i, text in enumerate(texts)}

    def __len__(self):
        return len(self.rows)

    def image(self, row):
        raw = self.reader.read(row['archive'], row['rgb_ref'])
        return Image.open(io.BytesIO(raw)).convert('RGB')

    def __getitem__(self, key):
        index, seed = key
        row = self.rows[index]
        if self.reader is None:
            self.reader = ShardReader(self.rows.root)
        rng = np.random.default_rng(seed)
        past = [] if rng.random() < .2 else [p for p in row['past'] if rng.random() >= .1]
        images = [(self.image(self.rows.raw(frame)), age) for frame, age in past]
        text = row['instruction'].strip()
        actions = ','.join(ACTION_NAMES[a][0] for a in row['history_action_ids'][-16:]) or 'none'
        content = [{'type':'image'}, {'type':'text','text': f'{text} Recent actions: {actions}.'}]
        prompt = self.processor.apply_chat_template([{'role':'user','content':content}],
                                                    tokenize=False, add_generation_prompt=True)
        label_bytes = self.reader.read(row.get('labels_archive',row['archive']),row['labels_ref'])
        with np.load(io.BytesIO(label_bytes),allow_pickle=False) as label:
            targets = {k:torch.from_numpy(label[v].copy()).float() for k,v in
                       [('hm','heatmap_target'),('msk','action_loss_mask'),
                        ('dist','action_class_distribution'),('ac','action_class_target')]}
        vector = torch.from_numpy(self.instructions[self.text_ids[text]].copy()).view(torch.bfloat16)
        return dict(image=self.image(row),chat=prompt,episode=row['episode'],node=row['node_id'],
                    past=images, instruction=vector, **targets)

    def collate(self, rows):
        batch = nav2_collate(rows,self.processor)
        images, owners = [], []
        ages = torch.zeros(len(rows),max(len(row['past']) for row in rows),dtype=torch.long)
        for i,row in enumerate(rows):
            for slot,(image,age) in enumerate(row['past']):
                owners.append(i)
                images.append(image)
                ages[i,slot] = age
        # Keep CPU history in separate chunks, checkpoint their vision forwards on GPU.
        history = []
        for start in range(0,len(images),4):
            out = self.processor.image_processor(images=images[start:start+4],return_tensors='pt')
            history.append((out['pixel_values'],out['image_grid_thw']))
        batch.update(history=history,owners=torch.tensor(owners,dtype=torch.long),ages=ages,
                     instructions=torch.stack([row['instruction'] for row in rows]))
        return batch
