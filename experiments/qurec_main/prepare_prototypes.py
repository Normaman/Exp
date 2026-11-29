"""Build five frozen text vectors on CPU; no restoration training or CUDA use."""
import argparse
import hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
from .prototypes import BANK_PATH,TEXTS,load_bank


def prepare(path=BANK_PATH):
    path=Path(path)
    if path.exists():load_bank(path);print(f'Using verified frozen text bank: {path}',flush=True);return path
    import clip
    torch.set_num_threads(2)
    print('Preparing five frozen CLIP text embeddings on CPU; model weights may download to ~/.cache/clip.',flush=True)
    model,_=clip.load('ViT-B/32',device='cpu',jit=False)
    model.eval().requires_grad_(False)
    with torch.no_grad():bank=F.normalize(model.encode_text(clip.tokenize(list(TEXTS))).float(),dim=-1).cpu()
    url=clip.clip._MODELS['ViT-B/32'];weight_hash=url.split('/')[-2]
    cache=Path.home()/'.cache/clip/ViT-B-32.pt'
    digest=hashlib.sha256()
    with cache.open('rb') as handle:
        for data in iter(lambda:handle.read(1024*1024),b''):digest.update(data)
    if digest.hexdigest()!=weight_hash:raise RuntimeError('CLIP model SHA256 differs from official download URL')
    path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix('.tmp')
    torch.save(dict(encoder='OpenAI CLIP ViT-B/32',texts=list(TEXTS),embeddings=bank,
                    model_url=url,model_sha256=weight_hash),temporary)
    temporary.replace(path);load_bank(path)
    print(f'Saved {list(bank.shape)} frozen text vectors: {path}; no CLIP model is needed in restoration inference.',flush=True)
    return path


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=BANK_PATH)
    prepare(parser.parse_args().output)
