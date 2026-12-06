"""Alternate DDP training and three-action Habitat rollout on the same allocation."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from common import sha256, write_json
from publish_metrics import sync

HERE = Path(__file__).resolve().parent


def publish_checkpoints(run, step, result, checkpoint, protocol):
    """Publish only completed evaluations. Replaying history must not rewind last."""
    entry = dict(step=step, sr=result['sr'], spl=result['spl'], protocol=protocol,
                 checkpoint=str(checkpoint.relative_to(run)))
    for name in ('best', 'last'):
        record = run/f'{name}.json'
        selected = entry
        if record.exists():
            old = json.loads(record.read_text())
            if old['protocol'] != protocol:
                raise ValueError('Cannot compare different evaluation panels')
            if name == 'last' and old['step'] > step:
                selected = old
            if name == 'best' and (old['sr'], -old['step']) > (entry['sr'], -step):
                selected = old
        weight = run/selected['checkpoint']
        if not weight.is_file():
            raise FileNotFoundError(weight)
        # The JSON is authoritative. Rebuild its symlink even after a partial publication.
        write_json(record, selected)
        link = run/f'{name}.pt.partial'
        link.unlink(missing_ok=True)
        link.symlink_to(selected['checkpoint'])
        link.replace(run/f'{name}.pt')


def main():
    p = argparse.ArgumentParser()
    for k in ('work','model','out','episodes','scenes','sim-python'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--gpus',type=int,nargs='+',required=True)
    p.add_argument('--micro',type=int,default=1)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--every',type=int,default=3000)
    p.add_argument('--limit',type=int,choices=(1,2,4,128,640),default=128)
    p.add_argument('--until-step',type=int)
    args = p.parse_args()
    if args.every<1 or args.micro<1 or 32%(args.micro*len(args.gpus)) or len(set(args.gpus))!=len(args.gpus) or args.limit<len(args.gpus):
        p.error('Check cadence, episode count, unique GPU IDs and global batch 32')
    for path in (args.episodes,args.scenes,args.sim_python,args.model,args.work):
        if not path.exists():
            p.error(f'Missing {path}')
    run = args.out.resolve()
    run.mkdir(exist_ok=True,parents=True)
    lock = (run/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    total = json.loads((args.work/'release-index.json').read_text())['steps']
    stop = args.until_step or total
    if not 1 <= stop <= total:
        p.error('Choose a valid training budget')
    protocol = dict(limit=args.limit,panel=sha256(HERE/'configs/panel640.json'),episodes=sha256(args.episodes),
                    config=sha256(HERE/'configs/vln_r2r.yaml'),horizon=3,action_budget=220)
    schedule = dict(protocol=protocol,every=args.every,world=len(args.gpus),micro=args.micro,
                    model=str(args.model.resolve()),work=str(args.work.resolve()))
    schedfile = run/'schedule.json'
    if schedfile.exists():
        old = json.loads(schedfile.read_text())
        if old != schedule and not (old['every'] == 5000 and args.every == 3000
                                    and dict(old, every=3000) == schedule):
            raise ValueError('Existing run has a different training/evaluation configuration')
    write_json(schedfile,schedule)
    train_env = dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(map(str,args.gpus)),TOKENIZERS_PARALLELISM='false')
    # Include past short-run targets so a resumed run evaluates any interrupted checkpoint before advancing.
    committed = {int(path.name[5:]) for path in (run/'train').glob('step-*')
                 if path.name[5:].isdecimal() and (path/'model.pt').is_file()}
    latest = max(committed, default=0)
    milestones = {n for n in committed if n <= stop}
    # Existing 5k runs can switch cadence without trying to train past steps again.
    first = (latest // args.every + 1) * args.every
    milestones.update(range(first, stop+1, args.every))
    if stop > latest:
        milestones.add(stop)
    for step in sorted(milestones):
        ck = run/'train'/f'step-{step:06d}'/'model.pt'
        if not ck.exists():
            subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nproc-per-node',str(len(args.gpus)),
                str(HERE/'train.py'),'--until-step',str(step),'--model',str(args.model),'--out',str(run/'train'),
                '--work',str(args.work),'--micro',str(args.micro),'--workers',str(args.workers)],env=train_env,check=True)
        out = run/f'eval-{step:06d}'
        if not (out/'summary.json').exists():
            if out.exists():
                out.rename(out.with_name(out.name+f'.incomplete-{time.time_ns()}'))
            subprocess.run([sys.executable,str(HERE/'evaluate.py'),'--model-python',sys.executable,
                '--sim-python',str(args.sim_python),'--joint',str(ck),'--model',str(args.model),
                '--episodes',str(args.episodes),'--scenes',str(args.scenes),'--out',str(out),
                '--limit',str(args.limit),'--gpus',*map(str,args.gpus)],check=True)
        result = json.loads((out/'summary.json').read_text())
        if not result['trace_verified'] or result['episodes'] != args.limit or result['joint'] != str(ck):
            raise ValueError('Incomplete or mismatched evaluation')
        publish_checkpoints(run,step,result,ck,protocol)
        if step >= min(latest,stop):
            sync(run)


if __name__ == '__main__':
    main()
