"""Balanced first-action exposures with a strict single-FFF quota."""
import collections,hashlib,random
from torch.utils.data import Sampler
GROUPS='FLRS'
def group(item):
 valid=sorted(set(b['actions'][0] for b in item['branches']))
 if not valid or not set(valid)<=set(GROUPS):raise ValueError('invalid branch first action')
 h=int.from_bytes(hashlib.sha256(item['sample_id'].encode()).digest()[:8],'big')
 return valid[h%len(valid)]
def is_single_fff(item):return {b['actions'] for b in item['branches']}=={'FFF'}


def draw_balanced(subgroups, quotas, rng, pools, count):
    sequence = []
    while len(sequence) < count:
        block = []
        for group_name, quota in quotas.items():
            for _ in range(quota):
                if not pools[group_name]:
                    pools[group_name] = subgroups[group_name][:]
                    rng.shuffle(pools[group_name])
                block.append(pools[group_name].pop())
        rng.shuffle(block)
        sequence.extend(block[:count-len(sequence)])
    return sequence


class BalancedSampler(Sampler):
 def __init__(self,items,num_samples,seed=20261027):
  self.seed=seed;self.num_samples=num_samples;self.groups={g:[] for g in GROUPS};self.group_by_index=[];self.fff=set()
  for i,item in enumerate(items):
   g=group(item);self.group_by_index.append(g);self.groups[g].append(i)
   if is_single_fff(item):self.fff.add(i)
  self.subgroups={'F_single_FFF':[i for i in self.groups['F'] if i in self.fff], 'F_other':[i for i in self.groups['F'] if i not in self.fff], 'L':self.groups['L'],'R':self.groups['R'],'S':self.groups['S']}
  self.quotas={'F_single_FFF':3,'F_other':7,'L':10,'R':10,'S':10}
  if any(not v for v in self.subgroups.values()):raise ValueError('empty first-action sampling subgroup')
  self.sequence=self._make();self.counts=collections.Counter(self.sequence);self.exposures=collections.Counter(self.group_by_index[i] for i in self.sequence)
 def _make(self):
  rng=random.Random(self.seed);pools={g:[] for g in self.subgroups}
  return draw_balanced(self.subgroups,self.quotas,rng,pools,self.num_samples)
 def __iter__(self):return iter(self.sequence)
 def __len__(self):return len(self.sequence)
 def report(self):
  d={}
  for g in GROUPS:
   v=[self.counts[i] for i in self.groups[g]];d[g]={'samples':len(v),'exposures':self.exposures[g],'unique_exposed':sum(x>0 for x in v),'min_repeats':min(v),'max_repeats':max(v),'mean_repeats':sum(v)/len(v)}
  fff_exposure=sum(self.counts[i] for i in self.fff)
  return {'seed':self.seed,'num_samples':self.num_samples,'allocation_per_40':self.quotas,'groups':d,'single_fff':{'samples':len(self.fff),'exposures':fff_exposure,'unique_exposed':sum(self.counts[i]>0 for i in self.fff)},'note':'each sample assigned to one eligible first-action group; all branches retained in loss; per-position marginal exposure differs from quota'}
