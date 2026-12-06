"""Instruction-conditioned visual compression and gated NAV2 memory."""
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F


sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'vendor'))
from bridge_model import Model
import nav2_lora_model_20261028 as lora
import nav2_factorized_20261030 as factorized
from common import BASE_SHA, BASE_UPDATE, WRITE_INTERVAL, sha256
from timeline import Timeline

D = 1024
VISION_DIM = 2560
TOKENS = 4


def pooled_patches(tokens, grid, merge):
    grids = grid.tolist()
    lengths = [t*(h//merge)*(w//merge) for t,h,w in grids]
    if sum(lengths) != len(tokens):
        raise ValueError('Merger output does not match image_grid_thw')
    images = []
    for (t,h,w), frame in zip(grids, torch.split(tokens, lengths, dim=0)):
        if t != 1 or h % merge or w % merge:
            raise ValueError('Expected one spatial grid per RGB frame')
        feature = frame.reshape(h//merge, w//merge, VISION_DIM).permute(2,0,1).float()
        local = F.avg_pool2d(feature, 2, stride=2, ceil_mode=True, count_include_pad=False)
        images.append((local.flatten(1).T.to(torch.bfloat16).contiguous(), local.shape[-1]))
    return images


@torch.no_grad()
def encode_instructions(backbone, tokenizer, instructions, device):
    inputs = tokenizer(instructions, padding=True, return_tensors='pt').to(device)
    hidden = backbone(**inputs, use_cache=False).last_hidden_state.float()
    mask = inputs['attention_mask'].unsqueeze(-1)
    return ((hidden * mask).sum(dim=1) / mask.sum(dim=1)).to(torch.bfloat16)


def load_base(model_path, checkpoint, device):
    from transformers import AutoModel, AutoProcessor
    if sha256(checkpoint) != BASE_SHA:
        raise ValueError('Expected the audited original 122897-step NAV2 checkpoint')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state['update'] != BASE_UPDATE or state['hidden_size'] != 2560:
        raise ValueError('Unexpected NAV2 base')
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    backbone = AutoModel.from_pretrained(model_path, dtype=torch.bfloat16, local_files_only=True).to(device)
    base = Model(backbone).to(device)
    base.head.load_state_dict(state['head'], strict=True)
    base.input_projection.load_state_dict(state['input_projection'], strict=True)
    lora.load_adapter(base, state['adapter'])
    base.requires_grad_(False).eval()
    return base, processor


class Compressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = nn.Sequential(nn.LayerNorm(VISION_DIM), nn.Linear(VISION_DIM, D))
        self.query = nn.Parameter(torch.empty(TOKENS, D).normal_(std=0.02))
        self.film = nn.Sequential(nn.Linear(VISION_DIM, 256), nn.GELU(), nn.Linear(256, 2 * D))
        self.attention = nn.MultiheadAttention(D, 8, batch_first=True)
        self.norm = nn.LayerNorm(D)
        self.ffn = nn.Sequential(nn.Linear(D, 4096), nn.GELU(), nn.Linear(4096, D))
        self.register_buffer('frequencies', 10000 ** (-torch.arange(D//4).float() / (D//4)),
                             persistent=False)
        self.register_buffer('cached_positions', None, persistent=False)

    def position_features(self, index, widths):
        rows = (index[None, :] // widths[:, None]).unsqueeze(-1) * self.frequencies
        cols = (index[None, :] % widths[:, None]).unsqueeze(-1) * self.frequencies
        return torch.cat((rows.sin(), rows.cos(), cols.sin(), cols.cos()), dim=-1)

    def precompute_positions(self, length, width):
        device = self.frequencies.device
        self.cached_positions = self.position_features(torch.arange(length, device=device),
                                                       torch.tensor([width], device=device))

    def forward(self, patches, widths, lengths, instruction, owners=None):
        index = torch.arange(patches.shape[1], device=patches.device)
        # Caching is enabled only for a verified uniform training feature grid.
        positions = self.cached_positions if owners is not None else None
        if positions is None:
            positions = self.position_features(index, widths)
        vision = self.vision(patches.float())
        vision = vision + positions.to(vision.dtype)
        modulation = self.film(instruction.float())
        if owners is not None:
            modulation = modulation.index_select(0, owners)
        gamma, beta = modulation.chunk(2, dim=-1)
        query = (1 + gamma.tanh())[:, None, :] * self.query + beta[:, None, :]
        read, _ = self.attention(query, vision, vision, key_padding_mask=index[None, :] >= lengths[:, None],
                                 need_weights=False)
        result = self.norm(query + read)
        return result + self.ffn(result)


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.compressor = Compressor()
        self.age = nn.Embedding(256, D)
        self.memory_type = nn.Parameter(torch.zeros(D))
        self.query = nn.Sequential(nn.LayerNorm(VISION_DIM), nn.Linear(VISION_DIM, D))
        self.attention = nn.MultiheadAttention(D, 8, batch_first=True)
        self.out = nn.Linear(D, VISION_DIM)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, state, tokens, ages, present, use_age=True, active=None):
        if active is None:
            active = present.any(dim=1).nonzero().flatten()
        if not active.numel():
            if self.training:
                # Every rank must reduce the same gradient buckets, including empty local batches.
                zero = sum(p.reshape(-1)[0] * 0 for p in self.parameters())
                return state + zero
            return state
        state_active = state[active]
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=state.is_cuda):
            source = tokens[active].float() + self.memory_type
            if use_age:
                source = source + self.age(ages[active].clamp(0, 255))[:, :, None, :]
            source = source.flatten(1, 2)
            valid = present[active].repeat_interleave(TOKENS, dim=1)
            query = self.query(state_active)
            read, _ = self.attention(query, source, source, key_padding_mask=~valid, need_weights=False)
            updated = state_active + self.out(read).float() * self.gate.tanh()
        return state.index_copy(0, active, updated)


class Policy(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.reader = Reader()
        self.reuse_instruction_modulation = False
        self.share_grid_prefix = False
        self.precompute_memory_active = False
        self.base.eval()

    def train(self, mode=True):
        self.reader.train(mode)
        self.base.eval()
        self.training = mode
        return self

    def compress(self, patches, widths, lengths, instructions, owners, present):
        if not patches.shape[0]:
            return patches.new_zeros((*present.shape, TOKENS, D))
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=patches.is_cuda):
            if self.reuse_instruction_modulation:
                tokens = self.reader.compressor(patches, widths, lengths, instructions, owners)
            else:
                tokens = self.reader.compressor(patches, widths, lengths, instructions[owners])
            tokens = tokens.to(torch.bfloat16)
        return tokens.new_zeros((*present.shape, TOKENS, D)).masked_scatter(
            present[:, :, None, None].expand(-1, -1, TOKENS, D), tokens)

    def encode(self, inputs, write=False):
        seen = []
        visual = self.base.backbone.visual
        hook = visual.register_forward_hook(lambda _m,_x,out:seen.append(out.pooler_output)) if write else None
        try:
            with torch.no_grad():
                result = self.base.backbone(**inputs,use_cache=False)
                text = self.base.input_projection(result.last_hidden_state.float())
                if write:
                    assert len(seen) == 1
                    frame = pooled_patches(seen[0], inputs['image_grid_thw'], visual.spatial_merge_size)
                else:
                    frame = None
        finally:
            if hook is not None:
                hook.remove()
        return text, frame

    def decode(self, text, mask, tokens, ages, present, enabled=True, use_age=True, memory_active=None):
        head = self.base.head
        count = text.shape[0]
        shared = self.share_grid_prefix and count > 1
        grid_batch = 1 if shared else count
        geometry = head.geom.unsqueeze(0).expand(grid_batch,-1,-1)
        cells = head.cell_embed.weight.unsqueeze(0).expand(grid_batch,-1,-1)
        x = head.query_in(torch.cat((geometry,cells),dim=-1))
        padding = ~mask.bool()
        for index, (ln1, self_attn, ln2, cross_attn, ln3, ffn, ln4) in enumerate(head.dec_layers):
            h = ln1(x)
            x = x + self_attn(h,h,h,need_weights=False)[0]
            if shared and index == 0:
                x = x.expand(count, -1, -1)
            x = x + cross_attn(ln2(x),text,text,key_padding_mask=padding,need_weights=False)[0]
            if enabled and index == 1:
                x = self.reader(x, tokens, ages, present, use_age, active=memory_active)
            x = ln4(x + ffn(ln3(x)))
        x = head.trunk(x)
        return head.hm_head(x).view(count,31,37),head.ac_head(x).view(count,31,37,3,4)

    def forward(self, inputs, patches, widths, lengths, instructions, owners, ages, present, memory_active=None):
        text, _ = self.encode(inputs)
        tokens = self.compress(patches, widths, lengths, instructions, owners, present)
        return self.decode(text, inputs['attention_mask'], tokens, ages, present, memory_active=memory_active)


class Bank:
    def __init__(self, episode, instruction, vector):
        self.episode = episode
        self.instruction = instruction
        self.vector = vector
        self.tick = 0
        self.timeline = Timeline()

    def begin(self, episode, instruction, tick):
        if (self.episode, self.instruction, self.tick) != (episode, instruction, tick):
            raise ValueError('Episode, instruction or decision time mismatch')
        return tick % WRITE_INTERVAL == 0

    def observe(self, feature):
        if self.tick % WRITE_INTERVAL == 0:
            if feature is None:
                raise ValueError('Expected a visual feature on a write decision')
            self.timeline.append(self.tick, feature)
        self.tick += 1

    def read(self, device):
        entries = self.timeline.entries()
        if entries:
            tokens = torch.stack([feature for _, feature in entries]).unsqueeze(0)
        else:
            tokens = torch.zeros((1, 0, TOKENS, D), device=device, dtype=torch.bfloat16)
        ages = torch.tensor([[self.tick - tick for tick, _ in entries]], device=device, dtype=torch.long)
        present = torch.ones_like(ages, dtype=torch.bool)
        return tokens, ages, present
