"""Model process for stateful, three-action Habitat evaluation."""
import argparse
import base64
import io
import json
import os
from pathlib import Path
import socket

from PIL import Image
import torch
from transformers import AutoModel

from common import BASE_SHA, MODEL_VERSION, model_fingerprint
from joint import load_joint_for_inference
from memory import Bank, Policy, encode_instructions, factorized, load_base


def serve(args):
    device = torch.device('cuda:0')
    active = (args.memory is not None or args.joint is not None) and not args.disable_memory
    if args.joint:
        policy, processor = load_joint_for_inference(args.model, args.joint, device)
        base = policy.base
        if active:
            # The memory FiLM uses official pure-text features in training and rollout.
            instruction_model = AutoModel.from_pretrained(args.model, dtype=torch.bfloat16, local_files_only=True).eval()
            instruction_model.language_model.to(device)
    else:
        base,processor = load_base(args.model,args.base,device)
        policy = Policy(base).to(device).eval()
        instruction_model = base.backbone
    if args.memory and not args.joint:
        record = torch.load(args.memory,map_location='cpu',weights_only=True)
        identity = record['identity']
        if (identity['base'],identity['version'],identity['model']) != (BASE_SHA,MODEL_VERSION,model_fingerprint(args.model)):
            raise ValueError('Memory checkpoint does not match the base model')
        policy.reader.load_state_dict(record['memory'],strict=True)
    banks = {}
    names = {0:'S',1:'F',2:'L',3:'R'}
    action_map = (1,2,3,0)
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as listener:
        listener.bind(str(args.socket))
        os.chmod(args.socket,0o600)
        listener.listen(1)
        print('MODEL_READY',active,flush=True)
        connection,_ = listener.accept()
        with connection, connection.makefile('rwb') as stream, torch.inference_mode():
            for raw in stream:
                request = json.loads(raw)
                if request.get('close'):
                    return
                environment = request.get('environment',0)
                if request.get('finish'):
                    banks.pop(environment,None)
                    continue
                instruction = request['instruction'].strip()
                should_write = False
                if active:
                    if request['tick']==0:
                        vector = encode_instructions(instruction_model,processor.tokenizer,[instruction],device)
                        banks[environment] = Bank(request['episode'],instruction,vector)
                    bank = banks[environment]
                    should_write = bank.begin(request['episode'],instruction,request['tick'])
                rgb = Image.open(io.BytesIO(base64.b64decode(request['rgb']))).convert('RGB')
                history = ','.join(names[x] for x in request['history'][-16:]) or 'none'
                prompt = instruction+' Recent actions: '+history+'.'
                chat = processor.apply_chat_template([{'role':'user','content':[{'type':'image'},{'type':'text','text':prompt}]}],
                                                     tokenize=False,add_generation_prompt=True)
                inputs = {k:v.to(device) for k,v in processor(images=[rgb],text=[chat],padding=True,return_tensors='pt').items()}
                text,picture = policy.encode(inputs,write=should_write)
                if active:
                    heatmap,actions = policy.decode(text,inputs['attention_mask'],*bank.read(device))
                    recent = [when for when,_ in bank.timeline.recent]
                    far = [when for when,_ in bank.timeline.far]
                    ages = [bank.tick-when for when in far+recent]
                else:
                    ages, recent, far = [], [], []
                    heatmap,actions = base.head(text,inputs['attention_mask'])
                winner = int(heatmap[0].flatten().argmax())
                r,c = divmod(winner,37)
                index = int(factorized.joint_logits(actions)[0,r,c].argmax())
                code = factorized.CODES[index]
                decoded = [action_map[(code>>bit)&3] for bit in (4,2,0)]
                if active:
                    feature = None
                    if should_write:
                        patch, width = picture[0]
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            feature = policy.reader.compressor(
                                patch.unsqueeze(0),torch.tensor([width],device=device),
                                torch.tensor([len(patch)],device=device),bank.vector)[0].to(torch.bfloat16)
                    bank.observe(feature)
                response = dict(chunk=decoded,peak=[r,c],class_index=index,memory_ages=ages,wrote=should_write,
                                recent_ticks=recent,far_ticks=far,
                                model_peak_gib=torch.cuda.max_memory_reserved()/2**30)
                stream.write((json.dumps(response)+'\n').encode())
                stream.flush()


if __name__=='__main__':
    parse=argparse.ArgumentParser(description=__doc__)
    for flag in ('model','socket'):
        parse.add_argument('--'+flag,required=True,type=Path)
    parse.add_argument('--base',type=Path)
    parse.add_argument('--joint',type=Path)
    parse.add_argument('--memory',type=Path)
    parse.add_argument('--disable-memory',action='store_true')
    args=parse.parse_args()
    if bool(args.base) == bool(args.joint) or (args.joint and args.memory):
        parse.error('Use --joint or --base with optional --memory')
    try:
        serve(args)
    finally:
        args.socket.unlink(missing_ok=True)
