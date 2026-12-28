"""Export the trained CNN as a compact graph. Run from this directory."""
import json, base64, io
import torch
import numpy as np
from PIL import Image
from model import load_model, transform

torch.set_num_threads(2)
net = load_model('data/cnn.npz')
data = np.load('data/results.npz')
x = torch.from_numpy(data['examples']).float()/255
images = []
for rgb in data['examples']:
    buf = io.BytesIO()
    Image.fromarray(rgb.transpose(1,2,0)).save(buf,format="PNG")
    images.append('data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode())

# A convolutional node summarizes one channel. The signed edge is the
# coefficient of largest magnitude in its 3x3 kernel after BN folding.
layers = []
with torch.no_grad():
    a=x
    def add(activations, weights=None):
        layers.append(dict(values=activations.numpy().round(6).tolist(),
                           weights=None if weights is None else weights.numpy().round(7).tolist()))
    add(x.mean((2,3)))
    for block in net[:4]:
        conv,bn = block[:2]
        w=(conv.weight*(bn.weight/(bn.running_var+bn.eps).sqrt())[:,None,None,None]).flatten(2)
        signed=w.gather(2,w.abs().argmax(2,keepdim=True)).squeeze(2)
        a=block(a)
        add(a.amax((2,3)),signed)
    pooled=net[4](a).flatten(1)
    add(pooled)
    scores=net[6](pooled).softmax(1)
    add(scores,net[6].weight)
    assert torch.allclose(scores,net(x).softmax(1),atol=2e-5)
    averaged=torch.stack([net(transform(x,i)).softmax(1) for i in range(8)]).mean(0)
    ref=data['probs'][np.unique(data['truth'],return_index=True)[1]]
    np.testing.assert_allclose(averaged.numpy(),ref,atol=2e-5)
with open('data/graph.json','w') as f:
    json.dump(dict(layers=layers,images=images,tta=averaged.tolist()),f,separators=(',',':'))
print('Verified all ten examples.', [len(l['values'][0]) for l in layers])
