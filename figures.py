"""Rebuild the class-level test figure from saved predictions."""
import numpy as np
import matplotlib.pyplot as plt
from report import NAMES, audit

cm = audit()
fig, ax = plt.subplots(figsize=(10, 7))
ax.imshow(cm, cmap='Blues', vmin=0, vmax=23)
for (i,j), value in np.ndenumerate(cm):
    if value:
        ax.text(j,i,str(value),ha='center',va='center',color='white' if value>12 else '#10273d')
ax.set(xticks=range(10),yticks=range(10),yticklabels=NAMES,
       xlabel='Predicted class index',ylabel='Galaxy Zoo morphology')
ax.set_yticklabels([f'{i}   {label}' for i,label in enumerate(NAMES)])
ax.set_title('Test galaxies by class  /  183 of 225 correct',loc='left',pad=18,fontsize=15)
for spine in ax.spines.values():
    spine.set_visible(False)
fig.tight_layout()
fig.savefig('figures/confusion.png',dpi=150)
