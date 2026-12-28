"""Generate one portable HTML file with frozen CNN weights and example images."""
import base64
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image

def encode(b):
    return base64.b64encode(b).decode()

d=np.load('artifacts/cnn.npz')
layers=[]
for i in range(4):
    w,b,scale,shift,mu,var=[d[f'{i}.{key}'] for key in
        ('0.weight','0.bias','1.weight','1.bias','1.running_mean','1.running_var')]
    factor=scale/np.sqrt(var+1e-5)
    layers.append((w*factor[:,None,None,None],(b-mu)*factor+shift))
layers.append((d['6.weight'],d['6.bias']))
payload=dict(weights=[[encode(x.astype('<f4').tobytes()) for x in pair] for pair in layers],
             names=['Perturbée','Fusion','Lisse ronde','Lisse ovale','Lisse allongée','Spirale barrée',
                    'Bras serrés sans barre','Bras ouverts sans barre','Tranche sans bulbe','Tranche avec bulbe'],
             examples=[])
for image in np.load('artifacts/results.npz')['examples']:
    buf=io.BytesIO()
    Image.fromarray(image.transpose(1,2,0)).save(buf,format='PNG')
    payload['examples'].append('data:image/png;base64,'+encode(buf.getvalue()))
html=Path('template.html').read_text().replace('/*DATA*/',json.dumps(payload)).replace('/*ENGINE*/',Path('demo.js').read_text())
Path('Galaxy10.html').write_text(html)
