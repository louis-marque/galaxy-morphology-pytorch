import numpy as np, matplotlib.pyplot as plt,json
from PIL import Image
from pathlib import Path
plt.rcParams.update({'font.size':10,'font.family':'serif','axes.spines.top':False,'axes.spines.right':False})
arms=['plain','augmented','resnet18']
def save(n):
 plt.savefig(n+'.pdf',bbox_inches='tight',pad_inches=.05);plt.close()
fig,axes=plt.subplots(2,4,figsize=(7,3.55),layout='constrained')
im=np.array(Image.open('g7.png'))
for j,a in enumerate(axes.flat):
 a.imshow(np.rot90(im if j<4 else im[:,::-1],j%4));a.axis('off');a.set_title(['Original','90°','180°','270°','Flip','Flip + 90°','Flip + 180°','Flip + 270°'][j],fontsize=10)
save('orbit')
fig,axes=plt.subplots(1,3,figsize=(8,2.7),sharey=True,layout='constrained')
D={}
for a,ax in zip(arms,axes):
 C=[];H=[]
 for seed in [17,42,91]:
  k='data/'+a+'_'+str(seed);z=np.load(k+'.npz');x=z['views'];y=z['truth'].astype(int)
  h=np.array(json.load(open(k+'.json')));ax.plot(np.arange(1,31),h,color='.65',lw=.8);H.append(h)
  m=x.mean(1);b=m.argmax(1);C.append(np.bincount(y*10+b,minlength=100).reshape(10,10))
  for t in (1,4,8):D.setdefault((a,t),[]).append(x[:,:t].mean(1).argmax(1)==y)
  if a=='augmented' and seed==42:
   for good in [True,False]:
    ii=np.where(((x[:,0].argmax(1)==y)!=good)&((b==y)==good)&(np.ptp(x.argmax(2),axis=1)>0))[0]
    i=ii[0];print('case',z['ids'][i],y[i],b[i],x[i].argmax(1),m[i].round(3),x[i,:,y[i]].round(3))
 ax.plot(np.arange(1,31),np.mean(H,0),color='k');ax.set_title(['CNN','Augmented CNN','ResNet-18'][arms.index(a)]);ax.set_xlabel('Epoch');ax.grid(axis='y',alpha=.25)
 print(a,np.argmax(H,1)+1,np.round(np.max(H,1),4))
axes[0].set_ylabel('Validation macro F1');save('learning')
M=sum(C);P=M/M.sum(1)[:,None]*100
print(M[0],M[6],M[7])
fig,ax=plt.subplots(figsize=(7,4.6))
ax.imshow(P,cmap='Greys',vmin=0,vmax=100,aspect='auto')
for (i,j),v in np.ndenumerate(P):
 if v>=.5:ax.text(j,i,f'{v:.0f}',color='w' if v>55 else 'k',ha='center',va='center')
ax.set(xticks=range(10),yticks=range(10),yticklabels=['0   Disturbed','1   Merging','2   Round','3   Oval','4   Elongated','5   Barred','6   Tight','7   Loose','8   No bulge','9   Bulge'],xlabel='Predicted class');save('matrix')
for a,b in [(('augmented',1),('augmented',8)),(('plain',1),('augmented',1))]:
 d=np.array(D[b],float)-D[a];v=d.mean(0);rng=np.random.default_rng(42);boot=np.zeros(5000)
 for c in range(10):
  r=v[y==c];boot+=rng.choice(r,(5000,len(r))).sum(1)/len(y)
 print(d.mean(1)*100,np.percentile(boot,[2.5,97.5])*100)
for a in arms:print(a,np.round([np.mean(D[a,t],1)*100 for t in (1,4,8)],2))
