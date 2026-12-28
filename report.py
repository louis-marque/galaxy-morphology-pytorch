"""Audit the archived test results without PyTorch or a dataset download."""
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

NAMES = ['Disturbed','Merging','Round smooth','Oval smooth','Elongated smooth',
         'Barred spiral','Tight unbarred','Loose unbarred','Edge-on, no bulge','Edge-on, bulge']


def scores(c):
    diagonal = np.diagonal(c, axis1=-2, axis2=-1)
    return np.stack([diagonal.sum(-1)/c.sum((-2,-1)),
                     (2*diagonal/(c.sum(-1)+c.sum(-2))).mean(-1)], axis=-1)


def audit():
    split = np.load('artifacts/split.npz')
    assert np.array_equal(np.sort(np.r_[split['train'],split['val'],split['test']]),np.arange(17675))
    d = np.load('artifacts/results.npz')
    for key in ['probs','views']:
        assert np.allclose(d[key].sum(-1),1) and np.all(d[key]>=0)
    assert (d['views'].mean(1).argmax(1)==d['labels']).sum()==179
    y, g = d['truth'], d['probs'].argmax(1)
    c = confusion_matrix(y,g)
    assert c.trace()==183 and len(y)==225
    rng = np.random.default_rng(42)
    boot = np.stack([rng.multinomial(row.sum(),row/row.sum(),size=10000) for row in c],axis=1)
    bounds = np.quantile(scores(boot),[.025,.975],axis=0)
    print(classification_report(y,g,target_names=NAMES,digits=3))
    for label,value,(lo,hi) in zip(['Accuracy','Macro F1'],scores(c),bounds.T):
        print(f'{label} {value:.4f} | 95% CI {lo:.4f} to {hi:.4f}')
    return c


if __name__ == '__main__':
    audit()
