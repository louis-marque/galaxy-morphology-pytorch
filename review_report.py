"""Generate Galaxy10_Review.pdf using the original repository archive."""
import numpy as np
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit,ImageReader
from PIL import Image
from review import review

data=np.load('artifacts/results.npz')
s=review(data['views'],data['labels'])
assert s['correct']==[173,177,179] and (s['shared_errors'],s['flagged_errors'],s['low_confidence_errors'])==(23,24,28)
pdf=Canvas('Galaxy10_Review.pdf',pagesize=(595,842))
pdf.setTitle('Galaxy10 | Can orientation reveal a classification error?')
pdf.setAuthor('Louis Marqué')
ink='#162C40'; teal='#006D69'; muted='#40586B'; rust='#AF4626'
def box(x,y,w,h,col):
    pdf.setFillColor(HexColor(col));pdf.rect(x,842-y-h,w,h,fill=1,stroke=0)
def t(y,txt,size=11,x=48,col=ink,b=False):
    pdf.setFillColor(HexColor(col));pdf.setFont('Helvetica-Bold' if b else 'Helvetica',size);pdf.drawString(x,842-y,txt)
def para(y,txt,size=11):
    for line in simpleSplit(txt,'Helvetica',size,495):
        t(y,line,size);y+=size*1.41
    return y
def page(n,tag):
    box(48,38,28,4,teal);t(64,'GALAXY10    /    '+tag,10,col=teal,b=True)
    t(64,'LOUIS MARQUÉ    /    ENSAI',9,x=414,col=muted,b=True)
    box(48,784,499,1,'#C6D4D9');t(804,'Independent project    /    January 2027    /    Source code and data notes on GitHub',9,col=muted)
    pdf.linkURL('https://github.com/louis-marque/galaxy-morphology-pytorch',(46,31,430,51))
    t(804,str(n)+'  /  2',9,x=521,b=True)
page(1,'COMPUTER VISION')
t(111,'Can orientation reveal',29,b=True)
t(145,'a classification error?',29,b=True)
para(180,'A spiral galaxy keeps its shape when we rotate its photograph. Does a convolutional neural network keep its prediction? I used Galaxy10 DECaLS to explore this question while learning PyTorch.',12)
x=data['examples'][5].transpose(1,2,0)
for k in range(8):
    z=np.rot90(x[:,::-1] if k>=4 else x,k%4)
    pdf.drawImage(ImageReader(Image.fromarray(z)),48+63*k,842-310,58,58)
    t(325,('M + ' if k>=4 else '')+str(90*(k%4))+'°',9,x=52+63*k,col=muted)
t(346,'One archived test example. M denotes a horizontal reflection before rotation. Counts below use validation data.',9,col=muted)
t(388,'The same network, three prediction rules',17,b=True)
para(413,'I held the trained CNN fixed and averaged its ten class probabilities across views before choosing the largest mean. A galaxy contributes one observation, even when the network sees eight views.')
for j,row in enumerate([('Views','Correct','Accuracy','Macro F1'),('Original','173 / 225','76.9%','0.769'),('Four quarter turns','177 / 225','78.7%','0.785'),('Four turns + reflected copies','179 / 225','79.6%','0.793')]):
    y=468+j*26;box(48,y-17,499,25,ink if not j else '#E6F3F0' if j==3 else '#F3F6F8')
    for pos,val in zip([58,277,373,462],row):t(y,val,10,pos,'#FFFFFF' if not j else ink,j in (0,3))
t(592,'11 errors corrected, 5 introduced',17,b=True)
para(618,'Averaging all eight views changed 18 labels. Two changed from one wrong class to another. The net improvement was six galaxies, or 2.67 percentage points. An exact two-sided McNemar test on the 16 changes in correctness gave p = 0.21. This sample leaves the benefit uncertain.')
para(710,'The eight transformations form a closed set. Turning or reflecting the input simply reorders its eight views, so their average is invariant up to rounding. This guarantee does not extend to an arbitrary angle or a change in the physical viewing direction.',10.5)
pdf.showPage()
page(2,'ERROR ANALYSIS')
t(108,'Which images should we review?',25,b=True)
para(144,'Suppose a reviewer can check 62 of the 225 validation galaxies. I compared two ways to choose them. Both aim to catch the same 46 errors made by the eight-view classifier.',12)
t(218,'Errors caught out of 46',14,b=True)
for j,(name,n,col) in enumerate([('Disagreement across views',24,rust),('Lowest mean confidence',28,teal)]):
    y=254+j*38;t(y,name,10.5,b=True);box(218,y-12,260,15,'#E7EDF0');box(218,y-12,260*n/46,15,col);t(y,str(n)+' / 46',11,497,col,True)
para(335,'Disagreement flags a galaxy if the eight individual class predictions are not unanimous. Confidence is the largest of the ten averaged probabilities. The second rule takes the 62 lowest values. Both rules use the same eight network passes.')
t(418,'The overlap explains the difference',16,b=True)
para(445,'The two lists shared 52 galaxies, including 23 errors. Of the ten images unique to each list, disagreement caught one additional error and low confidence caught five. The four-error difference rests on just 20 images.')
para(514,'Disagreement still identifies a difficult subset. The error rate was 24/62 (38.7%) when predictions varied and 22/163 (13.5%) when all views agreed. Agreement alone is therefore a poor reason to skip review altogether.')
t(595,'What remains to be tested',16,b=True)
para(621,'The pilot reserved 225 validation and 225 test galaxies. Later training kept those sets and used the remaining 17,225 images. The previously inspected test set has only averaged CNN predictions, so it cannot support this comparison. These analyses are exploratory.')
para(695,'The planned replication allocates 12,373 / 2,651 / 2,651 galaxies to training, validation and testing. It compares three training strategies across three seeds on the same catalogue. No replication scores are reported here.',10.5)
t(762,'Image adapted from Leung & Bovy, Galaxy10 DECaLS, CC BY 4.0. Zenodo DOI 10.5281/zenodo.10845026.',9,col=muted)
pdf.linkURL('https://doi.org/10.5281/zenodo.10845026',(48,74,545,96))
pdf.save()
