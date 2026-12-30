"""Recompute the original checkpoint's predictions on ten archived examples."""
import numpy as np
import torch
from model import load_model, transform
from study_v2 import infer, DEVICE
torch.set_num_threads(2)
d = np.load('artifacts/results.npz')
x = torch.from_numpy(d['examples'])
net = load_model('artifacts/cnn.npz').to(DEVICE)
p = infer(net,x,np.arange(10),8)
idx = [np.where(d['truth']==i)[0][0] for i in range(10)]
err = np.abs(p.mean(1)-d['probs'][idx]).max()
print('Maximum deviation',err)
assert err<1e-5
for i in range(10):
    print(i,p[i].argmax(1),p[i].mean(0).argmax(),p[i,:,i].round(2))
np.save('example_views.npy',p)
