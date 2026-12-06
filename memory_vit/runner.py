"""Habitat 0.2.4 runner. Commit the entire legal chunk before another inference."""
import argparse
import base64
import io
import json
from pathlib import Path
import socket
import time

import habitat
from habitat.config import read_write
import numpy as np
from PIL import Image
import measures


def run(args):
    config = habitat.get_config(str(args.config))
    with read_write(config):
        config.habitat.dataset.split = 'val_unseen'
        config.habitat.dataset.data_path = str(args.episodes)
        config.habitat.dataset.scenes_dir = str(args.scenes)
        config.habitat.environment.iterator_options.shuffle = False
        config.habitat.simulator.habitat_sim_v0.gpu_device_id = 0
        del config.habitat.simulator.agents.main_agent.sim_sensors['depth_sensor']
    env = habitat.Env(config=config)
    keys = {tuple(map(str,key)) for key in json.loads(args.panel.read_text())}
    if not keys or len(keys)<args.shards:
        raise ValueError('Need at least one episode per worker')
    episodes = [e for e in sorted(env.episodes,key=lambda e:e.scene_id)
                if (Path(e.scene_id).parent.name,str(e.episode_id)) in keys]
    if len(episodes) != len(keys):
        raise ValueError('Episode IDs differ from the selected evaluation panel')
    episodes = episodes[args.shard::args.shards]
    env.current_episode = episodes[0]
    env.reset()
    distance = env.get_metrics()['distance_to_goal']
    env.step(0)
    assert env.episode_over and bool(env.get_metrics()['success'])==(distance<3.)
    for _ in range(600):
        if args.socket.is_socket():
            break
        time.sleep(1)
    else:
        raise TimeoutError('Model did not expose its socket')
    args.out.mkdir(parents=True,exist_ok=False)
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as client:
        client.connect(str(args.socket))
        with client.makefile('rwb') as stream, (args.out/'results.jsonl').open('x') as results, (args.out/'decisions.jsonl').open('x') as trace:
            for episode in episodes:
                scene = Path(episode.scene_id).parent.name
                key = [scene,str(episode.episode_id)]
                env.current_episode = episode
                observation = env.reset()
                history = []
                tick = 0
                stopped = False
                blocked = 0
                turns = 0
                while len(history)<220 and not stopped:
                    start = time.monotonic()
                    rgb = np.asarray(observation['rgb'])
                    assert rgb.shape[:2]==(480,640) and rgb.any()
                    buffer = io.BytesIO()
                    Image.fromarray(rgb).convert('RGB').save(buffer,format='PNG',compress_level=0)
                    message = dict(rgb=base64.b64encode(buffer.getvalue()).decode(),instruction=episode.instruction.instruction_text,
                                   history=history,episode=key,tick=tick,environment=args.shard)
                    stream.write((json.dumps(message)+'\n').encode())
                    stream.flush()
                    answer = json.loads(stream.readline())
                    chunk = answer['chunk']
                    assert len(chunk)==3 and set(chunk)<={0,1,2,3}
                    latency = time.monotonic()-start
                    executed = []
                    for action in chunk:
                        if len(history)>=220:
                            break
                        position = env.sim.get_agent_state().position.copy() if action==1 else None
                        observation = env.step(action)
                        if position is not None:
                            blocked += int(np.linalg.norm(env.sim.get_agent_state().position-position)<1e-4)
                        turns += int(action in (2,3))
                        history.append(action)
                        executed.append(action)
                        if action==0:
                            stopped = True
                            break
                        if env.episode_over:
                            raise RuntimeError('Unexpected Habitat termination before learned STOP')
                    info=dict(scene=scene,episode_id=key[1],tick=tick,executed=executed,latency_s=latency,**answer)
                    trace.write(json.dumps(info)+'\n')
                    tick += 1
                metrics = env.get_metrics()
                row = dict(scene=scene,episode_id=key[1],success=float(metrics['success']),
                           spl=float(metrics['spl']),oracle_success=float(metrics['oracle_success']),
                           distance_to_goal=float(metrics['distance_to_goal']),steps=len(history),
                           stopped=stopped,truncated=not stopped,model_calls=tick,execution_horizon=3,
                           blocked_forward_steps=blocked,turns=turns)
                results.write(json.dumps(row)+'\n')
                results.flush()
                trace.flush()
                print('EPISODE',json.dumps(row),flush=True)
                stream.write((json.dumps(dict(finish=True,environment=args.shard))+'\n').encode())
                stream.flush()
            stream.write(b'{"close":true}\n')
            stream.flush()
    env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','episodes','scenes','panel','socket','out'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1)
    run(p.parse_args())
