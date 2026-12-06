"""Index all eligible states and causal frame locations in the published NAV2 release."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import sys

import numpy as np

from common import sha256, write_json

GROUPS = ('F_single_FFF', 'F_other', 'L', 'R', 'S')


def episode_key(row):
    fields = [row['archive'], row['scene'], str(row['episode']), row['instruction']]
    return hashlib.sha256(json.dumps(fields, ensure_ascii=False).encode()).digest()


def build_part(args):
    root, out, number, source, base = args
    from nav2_first_action_sampler_20261030 import group, is_single_fff

    dest = out / f'part-{number:02d}'
    dest.mkdir(exist_ok=True)
    if (dest / 'ready.json').exists():
        if json.loads((dest/'ready.json').read_text())['source_sha'] != source['sha256']:
            raise ValueError('Partial preparation belongs to a different source')
        return
    con = sqlite3.connect(dest / 'frames.tmp')
    con.execute('DROP TABLE IF EXISTS frames')
    con.execute('CREATE TABLE frames(ep BLOB, prefix BLOB, raw INTEGER, rgb_offset INTEGER, size INTEGER)')
    n = source['count']
    ids = np.empty(n, dtype=np.int32)
    groups = np.empty(n, dtype=np.uint8)
    texts, pending, digest = set(), [], hashlib.sha256()
    kept = 0
    with (root/source['manifest']).open('rb') as stream:
        for i, line in enumerate(stream):
            digest.update(line)
            row = json.loads(line)
            step = row['step']
            if step != len(row['prefix_actions']):
                raise ValueError(f'Invalid prefix in {number}/{i}')
            if step % 3:
                continue
            texts.add(row['instruction'].strip())
            raw = base + i
            ids[kept] = raw
            g = group(row)
            name = ('F_single_FFF' if is_single_fff(row) else 'F_other') if g == 'F' else g
            groups[kept] = GROUPS.index(name)
            kept += 1
            if step % 6 == 0:
                ref = row['rgb_ref']
                pending.append((episode_key(row),bytes(row['prefix_actions']),raw,ref['offset'],ref['size']))
                if len(pending) >= 8192:
                    con.executemany('INSERT INTO frames VALUES(?,?,?,?,?)',pending)
                    pending.clear()
    if i+1 != n or digest.hexdigest() != source['sha256']:
        raise ValueError(f'Release manifest disagrees for {number}')
    con.executemany('INSERT INTO frames VALUES(?,?,?,?,?)',pending)
    con.commit()
    con.close()
    np.save(dest/'ids.npy', ids[:kept])
    np.save(dest/'groups.npy', groups[:kept])
    write_json(dest/'instructions.json', sorted(texts))
    write_json(dest/'ready.json', dict(kept=kept, source_sha=source['sha256']))
    print('PART_INDEXED',number,kept,flush=True)


def main():
    p = argparse.ArgumentParser()
    for key in ('root','out'):
        p.add_argument('--'+key,type=Path,required=True)

    args = p.parse_args()
    root,out = args.root.resolve(),args.out.resolve()
    import fcntl
    out.mkdir(parents=True,exist_ok=True)
    lock = (out/'prepare.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/'release-index.json').exists():
        raise FileExistsError('Index already committed. Use the existing work directory or prepare a new one.')
    release = json.loads((root/'dataset_release.json').read_text())
    sources = release['train_sources']
    if release['version'] != 'route_semantic_fix_29_06db8fde42' or release['train_samples'] != 9076146 or not release['complete']:
        raise ValueError('Expected complete pinned HF release')
    starts = np.cumsum([0]+[s['count'] for s in sources])
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    tasks = [(root,out,i,s,int(starts[i])) for i,s in enumerate(sources)]
    with ProcessPoolExecutor(max_workers=min(12,len(sources))) as pool:
        list(pool.map(build_part,tasks))
    parts = [out/f'part-{i:02d}' for i in range(len(sources))]
    db = out/'ancestors.partial'
    if db.exists():
        db.unlink()
    con = sqlite3.connect(db)
    con.execute('PRAGMA journal_mode=OFF')
    con.execute('CREATE TABLE frames(ep BLOB,prefix BLOB,raw INTEGER,rgb_offset INTEGER,size INTEGER)')
    for part in parts:
        con.execute('ATTACH DATABASE ? AS part',(str(part/'frames.tmp'),))
        con.execute('INSERT INTO frames SELECT * FROM part.frames')
        con.commit()
        con.execute('DETACH DATABASE part')
    con.execute('CREATE INDEX lookup ON frames(ep,prefix)')
    bad = con.execute('SELECT 1 FROM frames GROUP BY ep,prefix HAVING min(rgb_offset)!=max(rgb_offset) OR min(size)!=max(size) LIMIT 1').fetchone()
    if bad:
        raise ValueError('Conflicting causal ancestor images')
    con.close()
    db.replace(out/'ancestors.sqlite')
    ids = np.concatenate([np.load(d/'ids.npy') for d in parts])
    groups = np.concatenate([np.load(d/'groups.npy') for d in parts])
    np.save(out/'ids.npy',ids)
    steps = (len(ids)+31)//32
    texts = sorted({text for d in parts for text in json.loads((d/'instructions.json').read_text())})
    write_json(out/'instructions.json',texts)
    from nav2_first_action_sampler_20261030 import draw_balanced
    quotas = dict(zip(GROUPS,(3,9,12,12,4)))
    buckets = {g:np.flatnonzero(groups==i).tolist() for i,g in enumerate(GROUPS)}
    draws = draw_balanced(buckets,quotas,random.Random(20261027),{g:[] for g in GROUPS},steps*32)
    order = np.asarray(draws,dtype=np.int64)
    np.save(out/'balanced.npy',order)
    identity = sha256(root/'dataset_release.json') + ':' + sha256(out/'ids.npy')
    write_json(out/'balanced.json',dict(states_sha256=identity,sequence_sha256=sha256(out/'balanced.npy'),
               per_40=quotas,pool_counts={g:len(v) for g,v in buckets.items()},draws=len(order),seed=20261027))
    write_json(out/'release-index.json',dict(root=str(root),states=len(ids),steps=steps,starts=starts.tolist(),
               sources=sources,identity=identity,instructions=len(texts),ancestors=sha256(out/'ancestors.sqlite')))
    print('FULL_INDEX_READY',len(ids),len(texts),flush=True)


if __name__=='__main__':
    main()
