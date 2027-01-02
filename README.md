# Does a CNN recognise a rotated galaxy?

[Full study · 12 pages](Galaxy10-Study.pdf) · [Summary · 4 pages](Galaxy10.pdf) · [Results](study/data/results.md) · [Training notebook](Galaxy10.ipynb) · [Open in Colab](https://colab.research.google.com/github/louis-marque/galaxy-morphology-pytorch/blob/main/Galaxy10.ipynb)

I started this personal project to learn PyTorch and explore how machine learning can help answer scientific questions. Turning a galaxy image by 90° preserves its morphology. Does a classifier keep the same answer? When it changes its mind, can that help us find mistakes?

<img src="study/orientations.png" alt="The same spiral galaxy under four quarter turns, with and without a horizontal reflection" width="680">

Each column adds a quarter turn. The bottom row starts from a horizontal reflection. The eight images are views of **one galaxy**, so they contribute one decision to the test score.

## What changed when I averaged the predictions?

I trained each model three times and evaluated each checkpoint on the same 2,651 galaxies. The table shows mean accuracy across seeds. For each galaxy, I averaged the class probabilities before choosing a label.

| Training | Original | Four rotations | Eight symmetries | Macro F1, eight views |
|---|---:|---:|---:|---:|
| Compact CNN | 73.71% | 76.95% | 77.47% | 0.7369 |
| CNN with augmentation | 77.19% | 78.70% | 78.98% | 0.7614 |
| Fine-tuned ResNet-18 with augmentation | 80.66% | 82.92% | **83.33%** | **0.8156** |

For the augmented CNN, averaging eight views corrected 336 predictions and introduced 194 errors across the three runs. The net gain was **1.79 percentage points** (95% paired bootstrap interval from 1.21 to 2.38). I resampled galaxies within class, keeping the three predictions for each galaxy together.

## Can disagreement identify errors?

When the augmented CNN predicted different labels across views, the averaged decision was wrong **47.6%** of the time. When all eight labels agreed, the error rate was **10.5%**.

For a practical comparison I gave two review rules the same number of slots per run. Across 2,255 slots, disagreement flagged 1,073 errors. Selecting the lowest-confidence predictions found 1,133. This exploratory comparison favours confidence ranking at that budget.

## Reproduce the analysis

The duplicate-removed Galaxy10 DECaLS catalogue contains 17,675 entries. Two stratified draws produced 12,373 training, 2,651 validation and 2,651 test images. The catalogue was also used for exploratory work. These are internal estimates. A different survey would provide a stronger generalisation check.

**Without a GPU**, run these commands from the repository root with Python 3.11 or later.

~~~bash
python -m pip install numpy matplotlib pillow
cd study
python restore.py
python verify.py
python analysis.py
~~~

[verify.py](study/verify.py) checks the split, predictions and scores. [analysis.py](study/analysis.py) reproduces the figures, bootstrap intervals and individual examples. The [exports](study/chunks/) store each prediction file in two parts. The restore script checks the SHA-256 of every file. The [results folder](study/data/) contains the split indices and validation histories, without model weights. [LaTeX sources and figures](Galaxy10-LaTeX.zip) compile with pdfLaTeX using main.tex.

**To train from scratch**, open the notebook above in Colab, select a GPU and run the cells in order. Review the code before granting Drive access. The notebook downloads the dataset from Zenodo, selects checkpoints by validation macro F1 and writes the results to MyDrive/Galaxy10/Galaxy10_results.zip. The code fingerprint in the published protocol identifies the training script used for the reported runs. The standalone notebook has been reorganised for distribution.

## Explore the network

[Open Galaxy10 Studio](https://galaxy10-studio-lm.gratefulconch128.chatgpt.site) · [Offline viewer](Galaxy10-Studio.html) · [3D source](Galaxy10-3D/)

The interactive demo illustrates how a compact CNN processes an image using separate example weights. Use the study exports above for the reported scores.

## Credits

[Galaxy10 DECaLS](https://doi.org/10.5281/zenodo.10845026) by W. Henry Leung and Jo Bovy, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Images originate from the DESI Legacy Imaging Surveys, with classifications from Galaxy Zoo volunteers. I resized, rotated and reflected the examples and shortened class labels.

Louis Marqué
