"""Atomic training checkpoints for the original four-rank NAV2 joint run."""
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist

from joint import restore_joint_weights


def latest_checkpoint(output):
    folders = (path for path in output.glob('step-*')
               if path.is_dir() and path.name.removeprefix('step-').isdecimal())
    return max(folders, key=lambda path: int(path.name.removeprefix('step-')), default=None)


def save_training_checkpoint(out, step, rank, device, optimizer, save_model):
    final = out/f'step-{step:06d}'
    shared = [None]
    if rank == 0:
        if final.exists():
            raise FileExistsError(final)
        shared[0] = tempfile.mkdtemp(prefix=f'.{final.name}-', dir=out)
    dist.broadcast_object_list(shared, src=0)
    stage = Path(shared[0])
    # ZeroRedundancyOptimizer owns one deterministic local AdamW shard per rank.
    state = dict(optimizer=optimizer.optim.state_dict(), cpu_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state(device))
    torch.save(state, stage/f'rank-{rank}.pt')
    if rank == 0:
        save_model(stage/'model.pt')
    dist.barrier()
    if rank == 0:
        stage.rename(final)
    return f'{final.name}/model.pt'


def load_training_checkpoint(folder, rank, policy, optimizer, identity):
    state = torch.load(folder/'model.pt', map_location='cpu', mmap=True, weights_only=True)
    step = int(folder.name.removeprefix('step-'))
    if state['step'] != step or state['identity'] != identity:
        raise ValueError('Checkpoint disagrees with the run identity or committed step')
    restore_joint_weights(policy, state)
    del state
    local = torch.load(folder/f'rank-{rank}.pt', map_location='cpu', mmap=True, weights_only=True)
    optimizer.optim.load_state_dict(local.pop('optimizer'))
    return step, local


def align_log(path, step):
    if not path.exists():
        if step:
            raise ValueError('Checkpoint has no training log')
        return
    with path.open() as stream:
        lines = [stream.readline() for _ in range(step)]
        trailing = bool(stream.read(1))
    if any(not line.endswith('\n') for line in lines):
        raise ValueError('Log ends before its committed checkpoint')
    if trailing:
        temporary = path.with_suffix('.partial')
        temporary.write_text(''.join(lines))
        temporary.replace(path)
