from collections import OrderedDict
import hashlib
import json
from pathlib import Path

BASE_UPDATE = 122897
BASE_SHA = 'f9413b976948a0a9469798fdf7afbd36675d579a04daff91db39801b01f03add'
RECENT_SLOTS = 16
FAR_SLOTS = 16
SLOTS = RECENT_SLOTS + FAR_SLOTS
WRITE_INTERVAL = 2
FEATURE_VERSION = 'qwen35-patches-local2x2-text-mean-bf16-v1'
MODEL_VERSION = 'nav2-v2-film-16recent-16far-d1024-v1'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def model_fingerprint(path):
    selected = sorted(f for f in Path(path).iterdir() if f.is_file() and f.suffix in ('.json', '.safetensors'))
    if not any(f.suffix == '.safetensors' for f in selected):
        raise ValueError(f'Model is missing weight shards: {path}')
    return hashlib.sha256(repr([(f.name, sha256(f)) for f in selected]).encode()).hexdigest()


def feature_files(work):
    return {name: sha256(work/name) for name in ('patches.bf16', 'patch-index.npy', 'instructions.npy')}


def write_json(path, value):
    tail = path.with_name(path.name + '.partial')
    tail.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tail.replace(path)


def safe_path(root, name):
    relative = Path(name)
    if not relative.parts or relative.is_absolute() or '..' in relative.parts:
        raise ValueError(f'Invalid snapshot-relative path: {name}')
    return root / relative


class ShardReader:
    def __init__(self, root):
        self.root = Path(root)
        self.handles = OrderedDict()

    def read(self, source, ref):
        if source not in self.handles:
            self.handles[source] = safe_path(self.root, source).open('rb')
            if len(self.handles) > 24:
                self.handles.popitem(last=False)[1].close()
        swap = self.handles[source]
        self.handles.move_to_end(source)
        swap.seek(ref['offset'])
        data = swap.read(ref['size'])
        if len(data) != ref['size']:
            raise EOFError(f'{source}: archive bytes are missing')
        return data
