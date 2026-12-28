"""Show the first test galaxy per class alongside its eight-view CNN prediction."""
import matplotlib.pyplot as plt
import numpy as np
from report import NAMES

data = np.load('artifacts/results.npz')
indices = np.unique(data['truth'], return_index=True)[1]
pred = data['probs'][indices].argmax(axis=1)
assert np.array_equal(data['truth'][indices], np.arange(10))
from matplotlib.patches import FancyBboxPatch
from matplotlib.transforms import Affine2D

fig = plt.figure(figsize=(14, 8.6), facecolor='white')
units = Affine2D().scale(1/1400, 1/860) + fig.transFigure
ink, gray, blue, orange = '#1d1d1f', '#62626a', '#0064c8', '#ae420a'


def card(x, y, w, h, radius, fill, border='none'):
    box = FancyBboxPatch((x, y), w, h, transform=units,
                         boxstyle=f'round,pad=0,rounding_size={radius}',
                         facecolor=fill, edgecolor=border, linewidth=.9, zorder=-1)
    fig.add_artist(box)


def label(x, y, text, size, color=ink, bold=False):
    fig.text(x, y, text, transform=units, va='center', fontsize=size,
             color=color, weight='bold' if bold else 'normal')


label(27, 803, 'Galaxy10', 23, blue, True)
label(217, 803, 'Ten galaxy morphologies', 23, ink, True)
label(29, 758, 'First test image per class. The CNN prediction appears below each reference label.', 14, gray)
for x, symbol, tint, color in [(1060,'✓  Match','#edf6ff',blue),(1205,'×  Mismatch','#fff3ea',orange)]:
    card(x, 783, 132 if x==1060 else 165, 40, 20, tint)
    label(x+20, 803, symbol, 13, color, True)

for k, (image, guess) in enumerate(zip(data['examples'], pred)):
    row, col = divmod(k, 5)
    x, y = 28+col*272, 405-row*345
    card(x, y-3, 256, 325, 22, '#f4f5f7')
    card(x, y, 256, 325, 22, 'white', '#dfe2e8')
    ax = fig.add_axes([(x+12)/1400, (y+81)/860, 232/1400, 232/860])
    im = ax.imshow(image.transpose(1,2,0), interpolation='bilinear')
    im.set_clip_path(FancyBboxPatch((0,0),1,1,boxstyle='round,pad=0,rounding_size=.063',transform=ax.transAxes))
    ax.axis('off')
    label(x+15, y+56, NAMES[k], 13.5, ink, True)
    same = k == guess
    label(x+15, y+25, ('✓  ' if same else '×  ')+NAMES[guess], 13, blue if same else orange)

label(29, 25, 'Galaxy10 DECaLS   ·   W. Henry Leung & Jo Bovy   ·   CC BY 4.0   ·   96 × 96 px   ·   doi.org/10.5281/zenodo.10845026', 12, gray)
fig.savefig('figures/galaxy-gallery-light.jpg', dpi=110, pil_kwargs={'quality':94,'subsampling':0})
