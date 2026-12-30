"""Galaxy10 v2. Train all nine runs before running evaluate. No v1 weights."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights
from model import cnn, transform
from train import read_data

SEEDS = (17, 42, 91)
ARMS = ('plain', 'augmented', 'resnet18')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def split(y):
    """Fixed counts, two stratified draws. Uniform weight per galaxy."""
    ids = np.arange(len(y))
    tr, other = train_test_split(ids, test_size=5302, stratify=y, random_state=2027)
    va, te = train_test_split(other, test_size=2651, stratify=y[other], random_state=2028)
    assert np.array_equal(np.sort(np.r_[tr, va, te]), ids)
    assert all(len(np.unique(y[a])) == 10 for a in (tr, va, te))
    return tr, va, te


def network(arm, pretrained):
    if arm != 'resnet18':
        return cnn()
    net = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    net.fc = nn.Linear(net.fc.in_features, 10)
    # Use fixed ImageNet statistics even in training mode.
    return nn.Sequential(FixedNorm(), net)


class FixedNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean', torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('sd', torch.tensor([.229,.224,.225])[None,:,None,None])

    def forward(self, x):
        return (x-self.mean)/self.sd


@torch.inference_mode()
def infer(model, x, ids, count):
    model.eval()
    out = []
    for ii in torch.as_tensor(ids).split(128):
        b = x[ii].to(DEVICE).float()/255
        out.append(torch.stack([model(transform(b,k)).softmax(1)
                                for k in range(count)], dim=1).cpu())
    return torch.cat(out).numpy()


def fit(x, y, tr, va, arm, seed, epochs, path, smoke):
    torch.manual_seed(seed)
    net = network(arm, not smoke).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4 if arm=='resnet18' else .001)
    order = np.random.default_rng(seed)
    aug = np.random.default_rng(seed+1000)
    grid = torch.arange(96*96,device=DEVICE).reshape(96,96)
    maps = torch.stack([transform(grid,k).flatten() for k in range(8)])
    best, history = -1, []
    for epoch in range(epochs):
        net.train()
        for ii in torch.as_tensor(order.permutation(tr)).split(64):
            b = x[ii].to(DEVICE).float()/255
            if arm != 'plain':
                codes = torch.tensor(aug.integers(8,size=len(ii)), device=DEVICE)
                b = b.flatten(2).gather(2,maps[codes,None,:].expand(-1,3,-1)).reshape_as(b)
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(net(b),y[ii].to(DEVICE))
            loss.backward()
            opt.step()
        pred = infer(net,x,va,1)[:,0].argmax(1)
        score = f1_score(y[va].numpy(),pred,average='macro',labels=np.arange(10),zero_division=0)
        history.append(float(score))
        if score > best:
            best = score
            torch.save(net.state_dict(),path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)
        print(path.stem, epoch+1, round(score,4),flush=True)
    path.with_suffix('.json').write_text(json.dumps(history))


def metrics(y,p):
    assert p.shape == (len(y),8,10) and np.isfinite(p).all()
    assert np.allclose(p.sum(2),1,atol=1e-5) and p.min()>=0
    data = {}
    for n in (1,4,8):
        a = p[:,:n].mean(1)
        pred = a.argmax(1)
        data[str(n)] = dict(accuracy=float((pred==y).mean()),
            macro_f1=float(f1_score(y,pred,average='macro',labels=np.arange(10),zero_division=0)),
            nll=float(-np.log(a[np.arange(len(y)),y].clip(1e-12)).mean()),
            confusion=confusion_matrix(y,pred,labels=np.arange(10)).tolist(),
            disagreement=float((np.ptp(p[:,:n].argmax(2),axis=1)>0).mean()))
    unstable = np.ptp(p.argmax(2),axis=1)>0
    wrong = p.mean(1).argmax(1)!=y
    data['error_counts'] = {
        group: [int((wrong & mask).sum()), int(mask.sum())]
        for group,mask in [('unstable',unstable),('stable',~unstable)]}
    return data


def paired(a,b,y):
    # One row per galaxy, each column is a matched seed. Do not pool as 3N.
    delta = (b==y[:,None]).astype(float)-(a==y[:,None])
    v = delta.mean(1)
    rng = np.random.default_rng(42)
    boot = np.zeros(5000)
    for cls in np.unique(y):
        z = v[y==cls]
        boot += rng.choice(z,(len(boot),len(z))).sum(1)/len(y)
    return dict(mean_pp=100*v.mean(), seed_pp=(100*delta.mean(0)).tolist(),
                ci95_pp=np.quantile(100*boot,[.025,.975]).tolist())


def archive():
    a = np.load('artifacts/results.npz')
    y,p = a['labels'],a['views']
    results = metrics(y,p)
    orig = p[:,0].argmax(1)==y
    final = p.mean(1).argmax(1)==y
    unstable = np.ptp(p.argmax(2),axis=1)>0
    gains, losses = int((~orig & final).sum()), int((orig & ~final).sum())
    print('v1 validation only')
    for n,m in results.items():
        if n == 'error_counts': continue
        print(n, round(m['accuracy']*len(y)),m['macro_f1'],m['nll'],m['disagreement'])
    print(gains,losses,binomtest(gains,gains+losses).pvalue)
    print('errors among unstable / stable',int((unstable & ~final).sum()),int((~unstable & ~final).sum()))
    assert (gains,losses,unstable.sum())==(11,5,62)


def run(args):
    smoke = args.mode=='smoke'
    if smoke:
        import tempfile
        tmp = tempfile.TemporaryDirectory()
        folder = Path(tmp.name)
        torch.set_num_threads(2)
        tr0, va0, te0 = split(np.arange(17675)%10)
        assert tuple(map(len,(tr0,va0,te0))) == (12373,2651,2651)
        tile = torch.arange(16).reshape(4,4)
        orbit = lambda z: {tuple(transform(z,i).flatten().tolist()) for i in range(8)}
        assert len(orbit(tile))==8
        assert all(orbit(transform(tile,i)) == orbit(tile) for i in range(8))
        x = torch.from_numpy(np.load('artifacts/results.npz')['examples'])
        y = torch.arange(10)
        tr,va,te = (np.arange(6),np.arange(6,8),np.arange(8,10))
        epochs,seeds = 1,(17,)
    else:
        if not args.dataset:
            raise ValueError('Pass the original, duplicate-removed HDF5 file.')
        folder = Path(args.out)
        folder.mkdir(exist_ok=True,parents=True)
        x,y = read_data(args.dataset)
        assert tuple(x.shape)==(17675,3,96,96)
        tr,va,te = split(y.numpy())
        epochs,seeds = 30,SEEDS
    manifest = dict(train=tr.tolist(),validation=va.tolist(),test=te.tolist(),
                    epochs=epochs,seeds=list(seeds),torch=str(torch.__version__),
                    version=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    meta = folder/'protocol.json'
    if meta.exists():
        if json.loads(meta.read_text()) != manifest:
            raise ValueError('Protocol mismatch. Use a new output directory.')
    elif args.mode=='evaluate':
        raise ValueError('Train before evaluation.')
    else:
        meta.write_text(json.dumps(manifest))
    runs = [(a,s,folder/f'{a}_{s}.pt') for a in ARMS for s in seeds]
    if args.mode!='evaluate':
        for a,s,path in runs:
            if not (path.exists() and path.with_suffix('.json').exists()):
                fit(x,y,tr,va,a,s,epochs,path,smoke)
        if not smoke:
            return
    if not all(p.is_file() and len(json.loads(p.with_suffix('.json').read_text()))==epochs
               for _,_,p in runs):
        raise RuntimeError('All checkpoints and validation histories are required.')
    if (folder/'summary.json').exists():
        raise FileExistsError('Evaluation already recorded.')
    truth = y[te].numpy()
    summary, labels = {}, {}
    for arm,seed,path in runs:
        net = network(arm,False)
        net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        views = infer(net.to(DEVICE),x,te,8)
        np.savez_compressed(path.with_suffix('.npz'),ids=te,truth=truth,views=views)
        summary[path.stem] = metrics(truth,views)
        for v in (1,4,8):
            labels.setdefault((arm,v),[]).append(views[:,:v].mean(1).argmax(1))
    def compare(u,v):
        return paired(np.stack(labels[u],1),np.stack(labels[v],1),truth)
    summary['primary_D4_vs_original'] = compare(('augmented',1),('augmented',8))
    summary['secondary_training_augmentation'] = compare(('plain',1),('augmented',1))
    lines = ['# Galaxy10 v2 | held-out results','',
             f'{len(te)} galaxies. Mean across {len(seeds)} seeds. Disagreement refers to raw views.',
             '', '| Training | Views | Accuracy | Macro F1 | NLL | Disagreement |',
             '|---|---:|---:|---:|---:|---:|']
    for a in ARMS:
        for v in ('1','4','8'):
            m = [summary[f'{a}_{s}'][v] for s in seeds]
            vals = [np.mean([z[key] for z in m]) for key in ('accuracy','macro_f1','nll','disagreement')]
            lines.append(f'| {a} | {v} | '+ ' | '.join(f'{z:.4f}' for z in vals)+' |')
    for key in ('primary_D4_vs_original','secondary_training_augmentation'):
        m = summary[key]
        lines.extend(['',f"**{key}**: {m['mean_pp']:+.2f} pp. Paired 95% CI {m['ci95_pp'][0]:+.2f} to {m['ci95_pp'][1]:+.2f} pp."])
    lines.extend(['','## Exploratory error counts after D4 averaging','',
                  '| Model | Unstable (errors / total) | Stable (errors / total) |','|---|---:|---:|'])
    for a,seed,path in runs:
        cnt = summary[path.stem]['error_counts']
        lines.append('| '+path.stem+' | '+' | '.join(f'{e}/{n}' for e,n in cnt.values())+' |')
    lines.extend(['','Intervals condition on the trained checkpoints and class counts. The source catalogue was used in v1.'])
    (folder/'results.md').write_text('\n'.join(lines))
    (folder/'summary.json').write_text(json.dumps(summary,indent=2))
    if smoke:
        print('Smoke test passed. No scientific results produced.')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['archive','smoke','train','evaluate'])
    parser.add_argument('dataset',nargs='?')
    parser.add_argument('--out',default='runs_v2')
    args = parser.parse_args()
    archive() if args.mode=='archive' else run(args)
