"""Run the fixed three-step evaluation panel and optionally compare an exact paired baseline."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import tempfile
import time

from common import WRITE_INTERVAL, write_json
from timeline import Timeline

HERE = Path(__file__).resolve().parent


def key(row):
    scene = row['scene'] if 'scene' in row else Path(row['scene_id']).parent.name
    return scene,str(row['episode_id'])


def paired(rows, baseline):
    old = {}
    paths = sorted(baseline.glob('rollouts_*/results.jsonl'))
    if not paths:
        paths = [baseline/'results.jsonl']
    for file in paths:
        for line in file.open():
            row = json.loads(line)
            pair = key(row)
            if row.get('execution_horizon') != 3 or pair in old:
                raise ValueError('Need unique results from a three-action baseline')
            old[pair] = row
    pairs = [(old[key(new)],new) for new in rows]
    gain = sum(not a['success'] and bool(b['success']) for a,b in pairs)
    loss = sum(bool(a['success']) and not b['success'] for a,b in pairs)
    n = gain+loss
    p = min(1.,2*sum(math.comb(n,k) for k in range(min(gain,loss)+1))/2**n)
    delta = (gain-loss)/len(pairs)
    radius = 1.96*math.sqrt(max(0.,(n/len(pairs)-delta**2)/max(1,len(pairs)-1)))
    return dict(baseline_sr=statistics.mean(a['success'] for a,_ in pairs),
                baseline_spl=statistics.mean(a['spl'] for a,_ in pairs),
                rescued=gain,harmed=loss,sr_delta=delta,mcnemar_exact_p=p,
                sr_delta_normal_ci95=[max(-1.,delta-radius),min(1.,delta+radius)])


def verify_traces(out, rows, enabled):
    previous = {}
    latencies = []
    peak_gib = 0.
    for file in sorted(out.glob('rollouts_*/decisions.jsonl')):
        for line in file.open():
            row = json.loads(line)
            episode = key(row)
            tick, actions, writes, stopped = previous.get(episode,(0,0,Timeline(),False))
            executed = row['executed']
            assert row['tick']==tick and not stopped
            assert 1<=len(executed)<=3 and executed==row['chunk'][:len(executed)]
            assert 0 not in executed[:-1]
            assert row['memory_ages']==[tick-write for write,_ in writes.entries()]
            assert row['recent_ticks']==[write for write,_ in writes.recent]
            assert row['far_ticks']==[write for write,_ in writes.far]
            should_write = enabled and tick%WRITE_INTERVAL==0
            assert row['wrote']==should_write
            if should_write:
                writes.append(tick, None)
            latencies.append(row['latency_s'])
            peak_gib = max(peak_gib,row['model_peak_gib'])
            actions+=len(executed)
            stopped=executed[-1]==0
            assert len(executed)==3 or stopped or actions==220
            previous[episode]=(tick+1,actions,writes,stopped)
    assert previous.keys()=={key(row) for row in rows}
    for row in rows:
        calls, actions, _, stopped = previous[key(row)]
        assert (calls,actions,stopped)==(row['model_calls'],row['steps'],row['stopped'])
        assert stopped or actions==220
    ordered = sorted(latencies)
    return dict(mean_call_seconds=statistics.mean(ordered), p95_call_seconds=ordered[math.ceil(len(ordered)*.95)-1],
                model_peak_gib=peak_gib)


def evaluation_hours(output, episodes, default):
    config = output.parent / 'evaluation_budget.json'
    overrides = json.loads(config.read_text()) if config.is_file() else {}
    hours = overrides.get(str(episodes), default)
    if isinstance(hours, bool) or not isinstance(hours, (int, float)) or not 0 < hours < math.inf:
        raise ValueError('Evaluation time budget must be a finite, positive number of hours')
    return hours


def evaluate(args):
    hours = evaluation_hours(args.out, args.limit, args.hours)
    source = json.loads((HERE/'configs/panel640.json').read_text())
    assert len(source)==640
    ordered = sorted(source,key=lambda key:(hashlib.sha256('/'.join(key).encode()).digest(),key))
    panel=ordered[:args.limit]
    if len(panel)<len(args.gpus):
        raise ValueError('Need at least one episode per GPU')
    if len(set(args.gpus))!=len(args.gpus):
        raise ValueError('GPUs must be unique')
    raw=subprocess.check_output(
        ['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits'],
        text=True)
    available={int(idx):uuid.strip() for idx,uuid,used,free,util in csv.reader(raw.splitlines())
               if (int(free)>=args.min_free_mib if args.min_free_mib else int(used)<100 and int(util)==0)}
    if set(args.gpus)-available.keys():
        raise ValueError('Choose only allocated, currently idle GPUs')
    args.out.mkdir(parents=True,exist_ok=False)
    panel_file=(args.out/'panel.json').resolve()
    write_json(panel_file,panel)
    print(json.dumps(dict(event='EVAL_STARTED', episodes=len(panel), time_limit_hours=hours)),flush=True)
    procs=[]
    handles=[]
    env=dict(os.environ,OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false',EGL_PLATFORM='surfaceless',
             __GLX_VENDOR_LIBRARY_NAME='nvidia',HABITAT_SIM_LOG='quiet',MAGNUM_LOG='quiet')
    with tempfile.TemporaryDirectory(prefix='nav2m-') as sockets:
        try:
            for i,gpu in enumerate(args.gpus):
                sock=str(Path(sockets)/str(i))
                model=[args.model_python,'-u',str(HERE/'model_server.py'),'--model',str(args.model),'--socket',sock]
                if args.joint:
                    model+=['--joint',str(args.joint)]
                else:
                    model+=['--base',str(args.base)]
                if args.memory:
                    model+=['--memory',str(args.memory)]
                if args.disable_memory:
                    model+=['--disable-memory']
                sim=[args.sim_python,'-u',str(HERE/'runner.py'),'--config',str(args.config),'--episodes',str(args.episodes),
                     '--scenes',str(args.scenes),'--panel',str(panel_file),'--socket',sock,'--out',str(args.out/f'rollouts_{i}'),
                     '--shard',str(i),'--shards',str(len(args.gpus))]
                for name,command in [('model',model),('sim',sim)]:
                    log=(args.out/f'{name}-{i}.log').open('x')
                    handles.append(log)
                    child_env=dict(env,CUDA_VISIBLE_DEVICES=available[gpu])
                    if name=='sim':
                        child_env['PYTHONPATH']=env.get('NAV2_SIM_PYTHONPATH','')
                        if env.get('NAV2_SIM_LD_LIBRARY_PATH'):
                            child_env['LD_LIBRARY_PATH']=env['NAV2_SIM_LD_LIBRARY_PATH']
                    else:
                        child_env['PYTHONPATH']=env.get('NAV2_MODEL_PYTHONPATH',env.get('PYTHONPATH',''))
                    procs.append(subprocess.Popen(command,env=child_env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
            deadline=time.monotonic()+hours*3600
            while True:
                statuses=[p.poll() for p in procs]
                if any(rc not in (None,0) for rc in statuses):
                    raise RuntimeError(f'Evaluation failed, inspect child logs: {statuses}')
                if all(code==0 for code in statuses):
                    break
                if time.monotonic()>deadline:
                    raise TimeoutError('Evaluation exceeded time budget')
                time.sleep(2)
        finally:
            for child in procs:
                if child.poll() is None:
                    os.killpg(child.pid,signal.SIGTERM)
            for child in procs:
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL)
                    child.wait()
            for handle in handles:
                handle.close()
    rows=[json.loads(row) for f in sorted(args.out.glob('rollouts_*/results.jsonl')) for row in f.open()]
    if len(rows)!=len(panel) or {key(row) for row in rows}!={tuple(k) for k in panel}:
        raise ValueError('Results do not match the requested panel')
    enabled=not args.disable_memory and (args.memory is not None or args.joint is not None)
    runtime = verify_traces(args.out,rows,enabled)
    score=dict(episodes=len(rows),successes=sum(int(row['success']) for row in rows),
               sr=statistics.mean(row['success'] for row in rows),spl=statistics.mean(row['spl'] for row in rows),
               execution_horizon=3,primitive_action_budget=220, memory=str(args.memory),
               joint=str(args.joint) if args.joint else None, enabled=enabled,trace_verified=True,
               time_limit_hours=hours, truncated=sum(row['truncated'] for row in rows),
               blocked_forward_steps=sum(row['blocked_forward_steps'] for row in rows),
               turns=sum(row['turns'] for row in rows), **runtime)
    if args.baseline:
        score.update(paired(rows,args.baseline))
        if args.limit==640:
            pilot={tuple(k) for k in ordered[:128]}
            screening=[row for row in rows if key(row) in pilot]
            score['panel128']=dict(episodes=len(screening),sr=statistics.mean(row['success'] for row in screening),
                                    spl=statistics.mean(row['spl'] for row in screening),**paired(screening,args.baseline))
    write_json(args.out/'summary.json',score)
    print(json.dumps(score),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for f in ('model','episodes','scenes','out'):
        p.add_argument('--'+f,required=True,type=Path)
    p.add_argument('--base',type=Path)
    p.add_argument('--joint',type=Path)
    for f in ('model-python','sim-python'):
        p.add_argument('--'+f,required=True)
    p.add_argument('--config',type=Path,default=HERE/'configs/vln_r2r.yaml')
    p.add_argument('--limit',type=int,default=128,choices=(1,2,4,128,640))
    p.add_argument('--gpus',type=int,nargs='+',default=[0])
    p.add_argument('--hours',type=float,default=2.)
    p.add_argument('--min-free-mib',type=int,default=0)
    p.add_argument('--memory',type=Path)
    p.add_argument('--disable-memory',action='store_true')
    p.add_argument('--baseline',type=Path)
    args = p.parse_args()
    if bool(args.base) == bool(args.joint) or (args.joint and args.memory):
        p.error('Use --joint or --base with optional --memory')
    evaluate(args)
