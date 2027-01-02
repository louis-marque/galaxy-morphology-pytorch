"""Reproduce the v1 analysis or score v2 exports. Run python review.py [file.npz ...]."""
from pathlib import Path
import sys
import numpy as np
from scipy.stats import binomtest


def review(p, y):
    p, y = np.asarray(p), np.asarray(y)
    if (p.shape != (len(y),8,10) or not len(y) or y.ndim != 1
            or not np.isin(y, np.arange(10)).all() or not (p >= 0).all()
            or not np.allclose(p.sum(2),1,atol=1e-5)):
        raise ValueError("Invalid labels or probabilities")
    pred = p.argmax(2)
    mean = p.mean(1)
    wrong = mean.argmax(1) != y
    initial = pred[:,0] != y
    flag = np.ptp(pred,axis=1) > 0
    k = int(flag.sum())
    low = np.zeros(len(y),bool)
    low[np.argsort(mean.max(1),kind='stable')[:k]] = True
    gain, loss = int((initial & ~wrong).sum()), int((~initial & wrong).sum())
    return dict(n=len(y), correct=[int((p[:,:j].mean(1).argmax(1)==y).sum()) for j in (1,4,8)],
                corrected=gain, introduced=loss,
                paired_p=binomtest(gain,gain+loss).pvalue if gain+loss else 1.,
                errors=int(wrong.sum()), budget=k, flagged_errors=int(wrong[flag].sum()),
                low_confidence_errors=int(wrong[low].sum()), shared=int((flag & low).sum()),
                shared_errors=int((flag & low & wrong).sum()))


if __name__ == '__main__':
    for name in sys.argv[1:] or ['artifacts/results.npz']:
        with np.load(name,allow_pickle=False) as data:
            # The original archive uses truth for a DIFFERENT sample (test).
            key = 'labels' if 'labels' in data else 'truth'
            print(Path(name).name, key, review(data['views'],data[key]))
