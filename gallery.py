"""Show the first test galaxy per class alongside its eight-view CNN prediction."""
import matplotlib.pyplot as plt
import numpy as np
from report import NAMES

data = np.load('artifacts/results.npz')
indices = np.unique(data['truth'], return_index=True)[1]
pred = data['probs'][indices].argmax(axis=1)
assert np.array_equal(data['truth'][indices], np.arange(10))
fig = plt.figure(figsize=(14, 8.6), facecolor='#0b1321')
white, mint, amber = '#f1f5fb', '#7fe0cd', '#ffb57e'
fig.text(.032,.93,'Galaxy10  /  Ten galaxy morphologies',color=white,fontsize=23,weight='bold')
fig.text(.033,.884,'First test image in each class   ·   Label above CNN prediction',color='#b6c4d8',fontsize=14)
fig.text(.71,.93,'✓  Match',color=mint,fontsize=14)
fig.text(.831,.93,'×  Mismatch',color=amber,fontsize=14)
for k,(image,guess) in enumerate(zip(data['examples'],pred)):
    row,col = divmod(k,5)
    x,y = .032+col*.19,.588-row*.391
    ax = fig.add_axes([x,y,.175,.175*14/8.6])
    ax.imshow(image.transpose(1,2,0),interpolation='bilinear')
    ax.axis('off')
    fig.text(x,y-.036,NAMES[k],color=white,fontsize=13.5,weight='bold')
    same = k==guess
    fig.text(x,y-.068,('✓  ' if same else '×  ')+NAMES[guess],
             color=mint if same else amber,fontsize=13)
fig.text(.032,.043,'Galaxy10 DECaLS   /   W. Henry Leung & Jo Bovy   ·   CC BY 4.0   ·   96 × 96 px   ·   doi.org/10.5281/zenodo.10845026',
         color='#a9bbd3',fontsize=12)
fig.savefig('figures/galaxy-gallery.jpg',dpi=115,pil_kwargs={'quality':94,'subsampling':0})
