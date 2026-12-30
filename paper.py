"""Generate the visual research note after check_views.py, from repository root."""
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader, simpleSplit
from PIL import Image
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score
a=np.load('artifacts/results.npz')
p=a['views'];y=a['labels'];ex=np.load('example_views.npy')
c=Canvas('Galaxy10_Orientation.pdf',pagesize=(595,842))
c.setTitle('Galaxy10 | What changes when a galaxy image turns?')
c.setAuthor('Louis Marqué')
ink='#10233D';blue='#165B8D';muted='#465F74';mint='#00766A';orange='#AB4629';pale='#E9F1F6'
def box(x,y,w,h,cl):
 c.setFillColor(cl);c.rect(x,y,w,h,fill=1,stroke=0)
def t(x,y,s,size=11,b=False,cl=ink):
 f='Helvetica-Bold' if b else 'Helvetica'
 assert x+c.stringWidth(s,f,size)<568,s
 c.setFont(f,size);c.setFillColor(cl);c.drawString(x,y,s)
def body(y,s,size=11.4,x=42,w=511,cl=ink):
 for l in simpleSplit(s,'Helvetica',size,w):
  t(x,y,l,size,False,cl);y-=size*1.38
 return y
def page(n,k,title):
 box(0,829,595,13,ink)
 t(42,795,'GALAXY10    /    RESEARCH NOTE                                      LOUIS MARQUÉ    •    ENSAI',10,True,blue)
 t(42,752,title,24,True)
 t(42,724,k,11,True,mint)
 box(42,50,510,1,pale)
 t(42,29,'30 DEC 2026     /     PYTORCH    +    STATISTICS',8,True,muted)
 t(310,29,'github.com/louis-marque/galaxy-morphology-pytorch',8,False,blue)
 c.linkURL('https://github.com/louis-marque/galaxy-morphology-pytorch',(305,21,510,44))
 t(527,29,f'{n} / 4',9,True)
def title(y,s):t(42,y,s,14,True)
def row(i,y0):
 for j in range(8):
  im=a['examples'][i].transpose(1,2,0)
  if j>=4:im=im[:,::-1]
  im=np.rot90(im,j%4)
  x=42+64*j
  c.drawImage(ImageReader(Image.fromarray(im.copy())),x,y0,60,60)
  lab=ex[i,j].argmax()
  t(x+2,y0-14,('M + ' if j>=4 else '')+str(90*(j%4))+'°',8,True,muted)
  t(x+2,y0-29,{0:'Disturbed',5:'Barred',7:'Loose'}[lab],9,True,mint if lab==i else orange)
page(1,'01    /    A controlled image experiment','What changes when a galaxy image turns?')
body(693,'A galaxy does not change its morphology when its photograph is rotated. Does a classifier keep its answer? I tested a compact convolutional network on ten morphology classes from Galaxy10 DECaLS.')
title(620,'One barred spiral, three different answers')
row(5,542)
body(491,'The first four images are quarter turns. The last four start with a left-right mirror (M). Under each image is the prediction for that view alone. The original prediction is wrong. Averaging the eight probability vectors recovers the reference class.',10.6)
title(405,'One tightly wound spiral, eight identical errors')
row(6,327)
body(276,'The network consistently predicts a loosely wound spiral. Averaging cannot fix a unanimous error. A stable decision can still be wrong.',10.6)
box(42,139,510,78,pale)
t(55,193,'What is measured here?',12,True)
body(173,'The two illustrations use archived test examples chosen to show contrasting behaviour. The quantitative comparison on the next pages uses all 225 validation galaxies from the first study.',10.4,55,480)
body(107,'Images: W. H. Leung and J. Bovy, Galaxy10 DECaLS v1, CC BY 4.0. DESI Legacy Imaging Surveys and Galaxy Zoo. Images resized, rotated and reflected. This note reanalyses saved outputs. The larger experiment on page 4 is a protocol.',9.4,cl=muted)
c.showPage()
page(2,'02    /    Validation results    •    One fixed CNN checkpoint','Learning a symmetry and enforcing it')
body(693,'During training, each image was randomly rotated by a multiple of 90° and optionally mirrored. This gives the network examples of symmetry. During inference, I held the weights fixed and changed only the prediction rule.')
title(619,'Three ways to classify the same 225 galaxies')
for i,rowdata in enumerate([['Rule','Correct','Accuracy','Macro F1','Log loss']]+[[label,str((p[:,:n].mean(1).argmax(1)==y).sum()),f'{(p[:,:n].mean(1).argmax(1)==y).mean():.2%}',f'{f1_score(y,p[:,:n].mean(1).argmax(1),average="macro"):.4f}',f'{-np.log(p[:,:n].mean(1)[np.arange(225),y]).mean():.4f}'] for label,n in [('Original',1),('Four rotations',4),('All eight views',8)]]):
 yy=577-i*30;box(42,yy-9,510,30,ink if not i else pale if i%2 else '#F7F9FA')
 for x,s in zip([54,216,292,380,472],rowdata):t(x,yy,s,10.6,i in [0,3],'white' if not i else ink)
body(454,'Macro F1 gives each class equal weight. Lower log loss means a better probability score. The four-view comparison is retrospective. Adding reflections costs four extra forward passes per image for two additional correct predictions overall.',10.6)
title(375,'Why averaging guarantees consistency')
body(346,'The eight transformations form the symmetry group D4 of a square. Let p(x) be the vector of ten predicted class probabilities. The prediction used for the last row is')
box(42,259,510,40,pale)
t(77,274,'q(x) = (1/8)  ×  sum of p(gx) over the eight transformations g in D4.',12,True,blue)
body(230,'Applying any transformation h in D4 first simply reorders the terms in the sum. Therefore q(hx) = q(x), up to rounding. This argument applies to quarter turns and reflections. It does not cover arbitrary angles or different physical viewing directions.')
title(142,'Architecture matters')
body(117,'In the original training log, ResNet-18 classified 176 of 225 validation galaxies correctly with either rule. Its macro F1 fell from 0.7801 to 0.7715. The public prediction archive supports an independent recomputation of the compact CNN results only.',10.5)
c.showPage()
page(3,'03    /    Paired analysis    •    Exploratory finding','When disagreement flags a hard case')
orig=p[:,0].argmax(1)==y
ok=p.mean(1).argmax(1)==y
u=np.ptp(p.argmax(2),axis=1)>0
body(691,'A galaxy counts as unstable if the winning class differs across any of its eight individual views. This happened for 62 of 225 validation galaxies. I checked how often the final averaged prediction was wrong in each group.')
title(616,'Error rate after averaging')
for i,(mask,nm,col) in enumerate([(u,'Unstable',orange),(~u,'Stable',mint)]):
 yy=570-i*54;count=int((~ok&mask).sum());n=mask.sum();rate=count/n
 t(42,yy,nm,11,True);box(114,yy-5,295,18,pale);box(114,yy-5,295*rate/.5,18,col)
 t(420,yy,f'{rate:.1%}   ({count}/{n})',11,True,col)
t(113,485,'0%',9,False,muted);t(390,485,'50%',9,False,muted)
body(458,'Reviewing the 62 unstable images would have captured 24 of the 46 errors. The other 22 errors were stable. The split was explored after seeing the results, so its value as a review rule needs testing on new predictions.')
title(373,'Did accuracy improve?')
for i,(txt,num) in enumerate([('Stayed correct',int((orig&ok).sum())),('Corrected',int((~orig&ok).sum())),('New errors',int((orig&~ok).sum())),('Stayed wrong',int((~orig&~ok).sum()))]):
 x=42+i*129;box(x,290,123,62,pale);t(x+10,322,str(num),18,True,blue);t(x+10,302,txt,10)
body(262,'Eleven corrections and five new errors imply a gain of six galaxies, or 2.67 percentage points. An exact two-sided McNemar test gives p = 0.210. This sample leaves substantial uncertainty about the direction and size of the gain.')
title(175,'Why the original test is limited')
body(147,'The first pilot used 1,500 images. The remaining 16,175 were later added to training, leaving 225 each for validation and test. The pilot had already examined the test set. Its final 183/225 score is descriptive. These nearly balanced splits also give rare classes more weight than the full catalogue.')
c.showPage()
page(4,'04    /    Protocol only    •    Full training and final scores pending','A larger, separated evaluation')
body(690,'The new protocol starts from all 17,675 duplicate-removed images. The same stratified split is used for every model. Only the validation set selects checkpoints. No model reuses the weights fitted in the earlier galaxy study.')
for i,(num,nm) in enumerate([('12,373','Training'),('2,651','Validation'),('2,651','Test')]):
 x=42+172*i;box(x,564,165,65,pale);t(x+12,599,num,20,True,blue);t(x+12,578,nm,11)
title(529,'Separate two interventions')
body(501,'Train the same compact CNN with and without random D4 augmentation. Add a fine-tuned ImageNet ResNet-18 with D4 augmentation as a reference. Run each configuration with seeds 17, 42 and 91. For each run, select the best single-view validation macro F1 over 30 epochs.')
body(420,'Primary comparison: accuracy of eight-view averaging versus the original view on the augmented CNN. Secondary comparison: single-view accuracy with versus without training augmentation. Record macro F1, log loss, confusion matrices and error counts by stability group.')
title(329,'How uncertainty is reported')
body(301,'For each galaxy, average paired correctness differences over the three seeds. Resample galaxies within classes 5,000 times and report percentile intervals alongside seed-level results. These intervals condition on the trained models. They do not measure all training variability.')
body(219,'This split is internal to the new experiment. The catalogue was explored in the earlier study. An independent survey would be needed to test transfer to a different observing environment.')
title(158,'Reproducibility and credit')
body(132,'Repository: study_v2.py, check_views.py and Galaxy10_v2.ipynb. The code path was tested on ten examples. The full dataset was unavailable during this revision. Data: Leung & Bovy, doi:10.5281/zenodo.10845026. See Dieleman et al. (2015) and Cohen & Welling (2016) on symmetry in CNNs. ChatGPT assisted with implementation, analysis and writing.',10)
c.showPage();c.save()
