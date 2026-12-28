"""Train on the archived split. Test labels are never scored during selection."""
import argparse
import hashlib
from pathlib import Path
import h5py
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import f1_score
from model import cnn, transform, predict, load_model


def read_data(path):
    with open(path, 'rb') as stream:
        if hashlib.file_digest(stream, 'md5').hexdigest() != 'a920094d5e470e3705f4691c0d6dff54':
            raise ValueError('Expected the original Galaxy10 DECaLS NoDuplicated HDF5.')
    with h5py.File(path) as f:
        y = torch.tensor(f['ans'][:].reshape(-1), dtype=torch.long)
        x = torch.empty((len(y), 3, 96, 96), dtype=torch.uint8)
        for start in range(0, len(y), 128):
            batch = torch.from_numpy(f['images'][start:start+128]).permute(0, 3, 1, 2)
            x[start:start+128] = F.interpolate(batch.float(), size=(96, 96),
                                                mode='bilinear', antialias=True).round().byte()
    return x, y


def train(path, epochs):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x, y = read_data(path)
    split = np.load('artifacts/split.npz')
    tr, va = split['train'], split['val']
    assert np.array_equal(np.sort(np.r_[tr, va, split['test']]), np.arange(len(y)))
    samples, target = x[tr].to(device), y[tr].to(device)
    valid = x[va].to(device).float()/255
    torch.manual_seed(42)
    net = cnn().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    order = torch.Generator().manual_seed(42)
    orientations = torch.Generator().manual_seed(43)
    pixels = torch.arange(96*96, device=device).reshape(96, 96)
    maps = torch.stack([transform(pixels, k).flatten() for k in range(8)])
    best = -1
    for epoch in range(1, epochs+1):
        net.train()
        for ids in torch.randperm(len(tr), generator=order).split(64):
            codes = torch.randint(8, (len(ids),), generator=orientations).to(device)
            ids = ids.to(device)
            batch = samples[ids].flatten(2).gather(2, maps[codes, None, :].expand(-1, 3, -1))
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(batch.reshape(-1, 3, 96, 96).float()/255), target[ids])
            loss.backward()
            opt.step()
        score = f1_score(y[va].numpy(), predict(net, valid, 1).argmax(1), average='macro')
        if score > best:
            best = score
            np.savez_compressed('candidate.npz', **{k: v.cpu().numpy() for k,v in net.state_dict().items()})
        print(f'Epoch {epoch} | validation macro F1 {score:.4f} | best {best:.4f}')
    chosen = load_model('candidate.npz').to(device)
    print('Validation macro F1, eight views:', f1_score(y[va].numpy(), predict(chosen, valid).argmax(1), average='macro'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--epochs', type=int, default=30)
    args = parser.parse_args()
    train(args.dataset, args.epochs)
