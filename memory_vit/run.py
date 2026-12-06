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

HERE = Path(__file__).resolve().parent


def publish_best(run, step, result, checkpoint, protocol):
    record = run/'best.json'
    if record.exists():
        old = json.loads(record.read_text())
        if old['protocol'] != protocol:
            raise ValueError('Cannot compare different evaluation panels')
        if result['sr'] <= old['sr']:
            return
    write_json(record,dict(step=step,sr=result['sr'],spl=result['spl'],protocol=protocol,
                           checkpoint=str(checkpoint.relative_to(run))))
    # best.json is authoritative and links directly to a committed checkpoint.


def main():
    p = argparse.ArgumentParser()
    for k in ('work','model','out','episodes','scenes','sim-python'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--gpus',type=int,nargs='+',required=True)
    p.add_argument('--micro',type=int,default=1)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--every',type=int,default=5000)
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
    if schedfile.exists() and json.loads(schedfile.read_text()) != schedule:
        raise ValueError('Existing run has a different training/evaluation configuration')
    write_json(schedfile,schedule)
    train_env = dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(map(str,args.gpus)),TOKENIZERS_PARALLELISM='false')
    # Include past short-run targets so a resumed run evaluates any interrupted checkpoint before advancing.
    milestones = set(range(args.every,stop+1,args.every)) | {stop}
    for path in (run/'train').glob('step-*'):
        n = int(path.name[5:])
        if n <= stop:
            milestones.add(n)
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
        publish_best(run,step,result,ck,protocol)


if __name__ == '__main__':
    main()
