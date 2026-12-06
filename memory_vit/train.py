"""Train NAV2, both LoRAs and the causal reader in one optimizer update."""
import argparse
import contextlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.optim import ZeroRedundancyOptimizer
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from common import model_fingerprint, sha256, write_json
from data import MemoryDataset
from joint import build
from joint_checkpoint import align_log, latest_checkpoint, load_training_checkpoint, save_training_checkpoint
from memory import factorized, lora

BATCH = 32
SEED = 20261129


def lr_factor(step,total):
    if step <= 30:
        return step/30
    return .1 + .45 * (1 + math.cos(math.pi*(step-30)/(total-30)))


def group_norm(params):
    grads = [p.grad.detach().float().norm() for p in params if p.grad is not None]
    if not grads:
        raise RuntimeError('Missing gradient for an entire optimizer group')
    return float(torch.stack(grads).norm())


def main():
    p = argparse.ArgumentParser()
    for name in ('model','work','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--until-step',type=int,required=True)
    p.add_argument('--micro',type=int,default=1)
    p.add_argument('--workers',type=int,default=2)
    args = p.parse_args()
    world,rank,local = (int(os.environ[k]) for k in ('WORLD_SIZE','RANK','LOCAL_RANK'))
    if args.micro < 1 or BATCH % (world*args.micro):
        raise ValueError('World size × microbatch must divide global batch 32')
    device = torch.device('cuda',local)
    torch.cuda.set_device(device)
    dist.init_process_group('nccl',device_id=device)
    torch.manual_seed(SEED)
    model_id = [model_fingerprint(args.model) if rank == 0 else None]
    dist.broadcast_object_list(model_id,src=0)
    cache = json.loads((args.work/'text-cache.json').read_text())
    if (cache['model'] != model_id[0] or cache['texts'] != sha256(args.work/'instructions.json')
            or (rank == 0 and cache['vectors'] != sha256(args.work/'instructions.npy'))):
        raise ValueError('Text cache must match Qwen initialization')
    policy,proc = build(args.model,device,True)
    dataset = MemoryDataset(args.work,proc)
    meta = dataset.rows.meta
    total = meta['steps']
    if not 1 <= args.until_step <= total:
        raise ValueError('Invalid update interval')
    order_path = args.work/'balanced.npy'
    order = np.load(order_path,mmap_mode='r')
    order_meta = json.loads((args.work/'balanced.json').read_text())
    if (order.shape != (BATCH*total,) or order_meta['states_sha256'] != meta['identity']
            or (rank == 0 and order_meta['sequence_sha256'] != sha256(order_path))):
        raise ValueError('Sampler does not match decision index')
    lang = [p for p in policy.base.backbone.language_model.parameters() if p.requires_grad]
    visual = [p for p in policy.base.backbone.visual.parameters() if p.requires_grad]
    nav = [*policy.base.input_projection.parameters(),*policy.base.head.parameters(),*policy.reader.parameters()]
    params = lang+visual+nav
    if {id(p) for p in params} != {id(p) for p in policy.parameters() if p.requires_grad}:
        raise RuntimeError('Unexpected trainable weights')
    rates = (6e-5,2e-5,6e-5)
    optim = ZeroRedundancyOptimizer([dict(params=group,lr=lr) for group,lr in zip((lang,visual,nav),rates)],
                                    optimizer_class=torch.optim.AdamW,betas=(.9,.999),weight_decay=.01,fused=True)
    identity = dict(recipe='nav2-vit-memory-v1',model=model_id[0],states=meta['identity'],
                    ancestors=meta['ancestors'],order=order_meta['sequence_sha256'],text=cache,
                    world=world,micro=args.micro,steps=total,batch=BATCH,seed=SEED,warmup=30,
                    language_lr=rates[0],visual_lr=rates[1],nav_lr=rates[2],
                    visual_targets=policy.visual_targets,visual_rank=16,visual_alpha=16)
    args.out.mkdir(parents=True,exist_ok=True)
    latest = latest_checkpoint(args.out)
    start,rng = load_training_checkpoint(latest,rank,policy,optim,identity) if latest else (0,None)
    if start >= args.until_step:
        raise ValueError('Choose a checkpoint target after the latest committed step')
    ddp = DistributedDataParallel(policy,device_ids=[local],broadcast_buffers=False,gradient_as_bucket_view=True)
    sampler = ((int(order[pos]),SEED+pos) for pos in range(BATCH*start+rank,BATCH*args.until_step,world))
    loader = iter(DataLoader(dataset,batch_size=args.micro,sampler=sampler,num_workers=args.workers,
                             collate_fn=dataset.collate,pin_memory=True))
    if rng:
        torch.set_rng_state(rng['cpu_rng'])
        torch.cuda.set_rng_state(rng['cuda_rng'],device)
    log = args.out/'train.jsonl'
    if rank == 0:
        align_log(log,start)
        write_json(args.out/'config.json',identity)
    accum = BATCH//(args.micro*world)
    for step in range(start+1,args.until_step+1):
        batches = [next(loader) for _ in range(accum)]
        counts = torch.tensor([sum(float(b['msk'].sum()) for b in batches),
                               sum(len(b['owners']) for b in batches)],device=device)
        dist.all_reduce(counts)
        denom = counts[0].clamp_min(1)
        totals = torch.zeros(2,device=device)
        optim.zero_grad(set_to_none=True)
        for i,batch in enumerate(batches):
            sync = contextlib.nullcontext() if i+1 == accum else ddp.no_sync()
            with sync:
                inputs = batch['inputs'].to(device)
                hm,ac = ddp(inputs,batch['history'],batch['instructions'].to(device),
                            batch['owners'].to(device),batch['ages'].to(device))
                label,distribution,mask = (batch[k].to(device) for k in ('hm','dist','msk'))
                if mask.bool().any():
                    lh,la,_ = factorized.loss(hm,ac,label,distribution,mask)
                else:
                    lh = torch.nn.functional.binary_cross_entropy_with_logits(hm,label,pos_weight=hm.new_tensor(10.))
                    la = ac.sum()*0
                heat,act = lh*(len(hm)/BATCH),la*(mask.sum()/denom)
                ((heat+act)*world).backward()
                totals += torch.stack((heat.detach(),act.detach()))
        grad = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        for g,lr in zip(optim.param_groups,rates):
            g['lr'] = lr*lr_factor(step,total)
        record = {}
        if step <= 3 or step % 20 == 0 or step == args.until_step:
            record['grad_after_clip'] = dict(vision=group_norm(visual),language=group_norm(lang),
                memory=group_norm(policy.reader.parameters()), compressor=group_norm(policy.reader.compressor.parameters()))
            if step == 1 and min(record['grad_after_clip'][k] for k in ('vision','language')) <= 0:
                raise RuntimeError('Fresh adapters failed the first-step gradient check')
        optim.step()
        dist.all_reduce(totals)
        if rank == 0:
            record.update(step=step,heatmap=float(totals[0]),action=float(totals[1]),grad_before_clip=float(grad),
                          gate=float(policy.reader.gate.detach()),history_frames=int(counts[1]),
                          lr_visual=optim.param_groups[1]['lr'],lr_language=optim.param_groups[0]['lr'],
                          lr_nav=optim.param_groups[2]['lr'])
            with log.open('a') as f:
                f.write(json.dumps(record)+'\n')
            if 'grad_after_clip' in record:
                print(json.dumps(record),flush=True)

    def save_model(path):
        torch.save(dict(identity=identity,step=step,adapters=lora.adapter_state(policy.base),
                        head=policy.base.head.state_dict(),input_projection=policy.base.input_projection.state_dict(),
                        memory=policy.reader.state_dict()),path)

    save_training_checkpoint(args.out,step,rank,device,optim,save_model)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
