"""Joint language/vision LoRA policy with the native NAV2 memory reader."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from common import model_fingerprint
from memory import Model, Policy, VISION_DIM, lora, pooled_patches


def install_visual(visual, rank=16, alpha=16):
    targets = []
    for i, block in enumerate(visual.blocks):
        for subpath in ('attn.qkv','attn.proj','mlp.linear_fc1','mlp.linear_fc2'):
            parent, key = subpath.rsplit('.',1)
            owner = block.get_submodule(parent)
            linear = getattr(owner,key)
            if not isinstance(linear,nn.Linear):
                raise TypeError(f'Expected a linear projection at visual.blocks.{i}.{subpath}')
            setattr(owner,key,lora.LoRALinear(linear,rank=rank,alpha=alpha))
            targets.append(f'blocks.{i}.{subpath}')
    if not targets:
        raise ValueError('Empty Qwen visual transformer')
    return targets


class JointPolicy(Policy):
    def train(self, mode=True):
        super().train(mode)
        self.base.backbone.language_model.train(mode)
        return self

    def history_patches(self, pixels, grid):
        vision = self.base.backbone.visual
        with torch.autocast(device_type=pixels.device.type,dtype=torch.bfloat16,enabled=pixels.is_cuda):
            merged = vision(pixels.to(vision.patch_embed.proj.weight.dtype),grid_thw=grid).pooler_output
        parts = pooled_patches(merged,grid,vision.spatial_merge_size)
        return tuple(p for p,_ in parts)

    def forward(self, inputs, history, instructions, owners, ages):
        device = ages.device
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=ages.is_cuda):
            hidden = self.base.backbone(**inputs,use_cache=False).last_hidden_state
        text = self.base.input_projection(hidden.float())
        patches, widths = [], []
        merge = self.base.backbone.visual.spatial_merge_size
        for pixels, grid in history:
            widths.extend(((grid[:,2]//merge+1)//2).tolist())
            parts = checkpoint(self.history_patches,pixels.to(device),grid.to(device),use_reentrant=False)
            patches.extend(parts)
        lengths = torch.tensor([len(p) for p in patches],dtype=torch.long,device=device)
        padded = (nn.utils.rnn.pad_sequence(patches,batch_first=True) if patches else
                  text.new_empty((0,0,VISION_DIM)))
        present = ages > 0
        tokens = self.compress(padded, torch.tensor(widths,dtype=torch.long,device=device),
                               lengths,instructions,owners,present)
        return self.decode(text,inputs['attention_mask'],tokens,ages,present)


def build(model_path, device, train):
    from transformers import AutoModel, AutoProcessor
    proc = AutoProcessor.from_pretrained(model_path,local_files_only=True)
    backbone = AutoModel.from_pretrained(model_path,dtype=torch.bfloat16,local_files_only=True)
    base = Model(backbone)
    policy = JointPolicy(base)
    # Initializing the extra adapters last preserves the baseline head and reader seed.
    policy.visual_targets = install_visual(backbone.visual)
    return policy.to(device).train(train), proc


def restore_joint_weights(policy, state):
    lora.load_adapter(policy.base,state['adapters'])
    policy.base.head.load_state_dict(state['head'])
    policy.base.input_projection.load_state_dict(state['input_projection'])
    policy.reader.load_state_dict(state['memory'])


def load_joint_for_inference(model_path, checkpoint, device):
    state = torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=True)
    if state['identity']['recipe'] != 'nav2-vit-memory-v1' or state['identity']['model'] != model_fingerprint(model_path):
        raise ValueError('Checkpoint/model mismatch')
    policy,proc = build(model_path,device,False)
    restore_joint_weights(policy,state)
    return policy,proc
