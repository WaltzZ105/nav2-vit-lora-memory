"""Only pure instruction vectors from the original, frozen Qwen are cached."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common import model_fingerprint, sha256, write_json


def main():
    from transformers import AutoModel, AutoProcessor
    from memory import encode_instructions
    p = argparse.ArgumentParser()
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    args = p.parse_args()
    work = args.work
    texts = json.loads((work/'instructions.json').read_text())
    identity = dict(model=model_fingerprint(args.model), texts=sha256(work/'instructions.json'))
    receipt = work/'text-cache.json'
    vectors = work/'instructions.npy'
    if receipt.exists():
        prior = json.loads(receipt.read_text())
        if prior != dict(identity, vectors=sha256(vectors)):
            raise ValueError('Instruction cache fingerprint mismatch')
        return
    model = AutoModel.from_pretrained(args.model,dtype=torch.bfloat16,local_files_only=True).eval()
    model.language_model.cuda()
    proc = AutoProcessor.from_pretrained(args.model,local_files_only=True)
    temp = work/'instructions.partial.npy'
    data = np.lib.format.open_memmap(temp,mode='w+',dtype=np.uint16,
                                     shape=(len(texts),model.config.text_config.hidden_size))
    with torch.inference_mode():
        for i in range(0,len(texts),8):
            data[i:i+8] = encode_instructions(model,proc.tokenizer,texts[i:i+8],'cuda').cpu().view(torch.uint16).numpy()
    del data
    temp.replace(vectors)
    write_json(receipt,dict(identity,vectors=sha256(vectors)))


if __name__ == '__main__':
    main()
