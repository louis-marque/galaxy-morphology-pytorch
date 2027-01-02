from pathlib import Path
import numpy as np,json
import matplotlib.pyplot as plt
d=Path('data')
p=json.loads((d/'protocol.json').read_text())
s=json.loads((d/'summary.json').read_text())
assert sorted(p['train']+p['validation']+p['test'])==list(range(17675))
fig,ax=plt.subplots(1,2,figsize=(9,3.2),layout='constrained')
truth=None
for i,a in enumerate(['plain','augmented','resnet18']):
 h=[];r=[];counts=[];cms=[]
 for seed in p['seeds']:
  k=f'{a}_{seed}'
  h.append(json.loads((d/(k+'.json')).read_text()))
  assert len(h[-1])==30
  z=np.load(d/(k+'.npz'));x=z['views'];y=z['truth']
  assert np.array_equal(z['ids'],p['test']) and (truth is None or np.array_equal(y,truth))
  truth=y
  assert x.shape==(2651,8,10) and np.allclose(x.sum(2),1) and x.min()>=0
  row=[]
  for n in [1,4,8]:
   q=x[:,:n].mean(1);b=q.argmax(1);m=np.bincount(y.astype(int)*10+b,minlength=100).reshape(10,10)
   f=(2*m.diagonal()/(m.sum(0)+m.sum(1))).mean()
   assert np.array_equal(m,s[k][str(n)]['confusion']) and np.isclose(f,s[k][str(n)]['macro_f1']) and np.isclose((b==y).mean(),s[k][str(n)]['accuracy'])
   row.extend([(b==y).mean()*100,f])
   if n==1: orig=b==y
  cms.append(m);u=np.ptp(x.argmax(2),axis=1)>0;w=b!=y
  counts.append([sum(w&u),sum(u),sum(w&~u),sum(~u),sum(~orig&~w),sum(orig&w),sum(w[np.argsort(q.max(1))[:sum(u)]])])
  r.append(row)
 print(a,np.round(np.mean(r,0),5),np.sum(counts,0),np.round(np.array(r)[:,4],2))
 M=sum(cms);print(M.sum(1)//3,np.round(M.diagonal()/M.sum(1)*100,1))
 style=dict(color=['.56','.25','k'][i],ls=[':', '--','-'][i],label=['CNN','CNN + augmentation','ResNet-18'][i])
 ax[0].plot(range(1,31),np.mean(h,0),**style)
 ax[1].plot([0,1,2],np.mean(r,0)[::2],marker='o',**style)
ax[0].set(xlabel='Epoch',ylabel='Validation macro F1')
ax[1].set(xticks=[0,1,2],xticklabels=['Original','4 rotations','8 symmetries'],ylabel='Test accuracy (%)')
for t in ax:
 t.spines[['top','right']].set_visible(False);t.grid(axis='y',alpha=.2)
ax[0].legend(frameon=False,fontsize=8)
fig.savefig('scores.pdf')
