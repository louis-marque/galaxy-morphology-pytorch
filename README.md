# Galaxy10 · Does a CNN recognise a rotated galaxy?

I started this project to learn PyTorch and explore how machine learning can support scientific analysis. The same galaxy can appear at any angle in an image. I wanted to know when a classifier changes its mind, and whether that helps identify errors.

[Two-page report](Galaxy10_Review.pdf) · [Interactive CNN](https://galaxy10-studio-lm.gratefulconch128.chatgpt.site) · [Replication notebook](Galaxy10_v2.ipynb)

## What I found on 225 validation galaxies

| Prediction rule | Correct | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Original view | 173 | 76.9% | 0.769 |
| Mean over four quarter turns | 177 | 78.7% | 0.785 |
| Mean over four turns and their mirror images | 179 | 79.6% | 0.793 |

Averaging eight views fixed 11 mistakes and introduced five. The net gain of six correct classifications is uncertain (paired exact McNemar test, p = 0.21).

**If I could review 62 images, which would I choose?** The model disagreed with itself on 62 galaxies. This flagged 24 of the 46 errors made after averaging. Selecting the 62 lowest-confidence predictions instead caught 28. Both lists included the same 23 errors. This is a retrospective comparison on a single checkpoint. The review budget came from the number of disagreements.

Confidence here means the maximum of the averaged probabilities. Each galaxy counts once. The original test set was inspected during development and lacks the per-view predictions needed to repeat this comparison.

## Reproduce the comparison without a GPU

```bash
pip install numpy scipy pillow reportlab
python review.py
python -m unittest test_review
python review_report.py
```

For v2, run `python review.py path/to/predictions/*.npz` on the per-run prediction files. The secondary analysis compares both rules at each run's own disagreement count. The primary endpoint remains unchanged.

[Original four-page report](Galaxy10_Orientation.pdf) · [Run the larger study in Colab](https://colab.research.google.com/github/louis-marque/galaxy-morphology-pytorch/blob/galaxy10-review/Galaxy10_v2.ipynb)

## Larger study (v2) — full training pending

The new stratified split allocates 12,373 images to training, 2,651 to validation and 2,651 to testing. The catalogue has previously been used in v1. All nine runs start independently of the archived weights. Three seeds compare a CNN with and without training augmentation and a fine-tuned ResNet-18 reference. Each checkpoint is evaluated on one, four and eight views. The primary comparison measures the effect of eight-view averaging on the augmented CNN.

In Colab select a GPU, run all cells and authorize Drive access. If the download fails, place Galaxy10_DECals_NoDuplicated.h5 in MyDrive/Galaxy10_v2 and rerun. The notebook exports Galaxy10_results_v2.zip there. Keep datasets, checkpoints and local outputs out of version control.

Local workflow with Python 3.11 from the repository root

```bash
pip install torch torchvision numpy scipy h5py scikit-learn reportlab pillow
python study_v2.py archive
python check_views.py
python paper.py
python study_v2.py smoke
# Full study requires the original HDF5 and access to ImageNet weights
python study_v2.py train Galaxy10_DECals_NoDuplicated.h5
python study_v2.py evaluate Galaxy10_DECals_NoDuplicated.h5
```

The smoke test checks code paths on ten archived examples. Only a full run can produce v2 performance estimates. All demos and scores below refer to v1.

[Explore the analysis](analysis.ipynb) · [Download the offline classifier](Galaxy10.html) · [Inspect the CNN](model.py)

### Explore the CNN in 3D

<a href="https://galaxy10-studio-lm.gratefulconch128.chatgpt.site"><img src="figures/launch-studio.png" width="310" alt="Launch Galaxy10 Studio"></a>

[Open the interactive 3D demo](https://galaxy10-studio-lm.gratefulconch128.chatgpt.site) · [Offline HTML](Galaxy10-Studio.html) · [Source and build instructions](Galaxy10-3D/)

Click the button or the image below to open the live demo in a WebGL 2 browser. Choose one of ten galaxies, rotate the network and step through its layers. The diagram simplifies the connections and shows the original view. The results panel compares the original prediction with the average over eight orientations.

[![Galaxy10 Studio showing the second convolutional block and predictions for a barred spiral](figures/galaxy10-studio.png)](https://galaxy10-studio-lm.gratefulconch128.chatgpt.site)

### Test examples

![Ten Galaxy10 test galaxies with observed labels and eight-view CNN predictions. The disturbed and tightly wound examples are both mistaken for loosely wound spirals.](figures/galaxy-gallery-light.jpg)

Compare the second and third galaxies in the bottom row. Their spiral arms wind differently, yet the CNN assigns both to the same class. The gallery shows the first test example from each class, including both mistakes. [Image credits](#data-credit) · [Rebuild the gallery](gallery.py)

## Try the classifier

Download the raw HTML file from GitHub and open it locally in a modern browser. Choose one of the ten examples or import a centered galaxy image. Toggle eight-view averaging to compare predictions. The French interface shows the four highest scores. All computation runs locally in a web worker. Uploaded images stay on your device.

The demo embeds the trained weights and one resized test example per class. It folds batch normalization into convolution weights. The ten example predictions match the PyTorch classes, with maximum absolute probability error below 0.000001 in a JavaScript engine check. Browser resizing of new images can differ from training preprocessing. Treat scores as uncalibrated, especially on images from other surveys.

## Archived experiment (v1)

The source contains 17,675 images after duplicate removal. I first selected 150 galaxies per class for a pilot and made a stratified 70/15/15 split. I retained the validation and test sets, then expanded training with all remaining images. The final split contains **17,225 training, 225 validation and 225 test** galaxies. The evaluation sets are nearly balanced, while training retains the remaining class imbalance.

The network has four convolutional blocks with 16, 32, 64 and 96 channels. Each applies batch normalization, ReLU and max pooling. Adaptive pooling produces 3 × 3 features per channel. A linear layer predicts ten classes. Training used 96 × 96 RGB images, AdamW, a learning rate of 0.001, batches of 64 and 30 epochs. Each training image received a random quarter turn and optional reflection. Epoch 28 achieved the highest single-view validation macro F1 in the final run.

I compared the original view with the average of eight softmax vectors from the dihedral group of the square. The ensemble gave both networks equal weight. For ResNet-18, I started with frozen ImageNet features, progressively unfroze residual stages and then trained all layers for 20 epochs with cosine decay. The table records the final Colab comparison. The included training script focuses on the selected CNN.

| Validation strategy | Correct | Accuracy | Macro F1 |
|---|---:|---:|---:|
| CNN, original | 173 | 76.89% | 0.7690 |
| **CNN, eight views** | **179** | **79.56%** | **0.7933** |
| ResNet-18, original | 176 | 78.22% | 0.7801 |
| ResNet-18, eight views | 176 | 78.22% | 0.7715 |
| Ensemble, original | 176 | 78.22% | 0.7796 |
| Ensemble, eight views | 177 | 78.67% | 0.7766 |

## Where the model fails

![Confusion matrix showing counts for each of the ten classes](figures/confusion.png)

The CNN identified all 23 edge-on galaxies with a bulge, but only 7 of 22 disturbed galaxies. Seven of the 23 tightly wound unbarred spirals were classified as loosely wound. These distinctions deserve closer inspection before extending the classifier to other surveys.

| Selected CNN on test | Estimate | 95% bootstrap interval |
|---|---:|---:|
| Accuracy | 81.33% | 76.89–85.33% |
| Macro F1 | 0.8041 | 0.7544–0.8486 |

Intervals use 10,000 resamples within true classes, with one observation per galaxy. They condition on a fitted checkpoint and the class mix. Training variability and model selection are outside these intervals. An early baseline already used the test split. Treat this as a project benchmark. A fresh holdout would provide stronger evidence of generalization.

## Reproduce the original results (v1)

Use Python 3.11 or 3.12 from the repository root. To audit the saved predictions without PyTorch or the original dataset, run

```bash
python -m pip install numpy scikit-learn
python report.py
```

For the full workflow, install the remaining dependencies and check the checkpoint against the examples.

```bash
python -m pip install -r requirements.txt
python verify.py
python figures.py
python gallery.py
python build_demo.py
```

Open [analysis.ipynb](analysis.ipynb) in Jupyter with the same environment. For an optional browser check, install Playwright, run `python -m playwright install chromium`, then run `python check_demo.py`.

To retrain, download [Galaxy10_DECals_NoDuplicated.h5](https://zenodo.org/records/10845026/files/Galaxy10_DECals_NoDuplicated.h5?download=1) and run

```bash
python train.py Galaxy10_DECals_NoDuplicated.h5
```

The script verifies the source checksum, uses the saved split and writes a new candidate.npz. The original weights remain intact. Training used a Colab T4 GPU. Hardware and library differences can change the best epoch.

## Included artifacts

- [cnn.npz](artifacts/cnn.npz) contains the selected PyTorch state dictionary as numeric arrays.
- [split.npz](artifacts/split.npz) contains zero-based HDF5 row indices in the original experiment order.
- [results.npz](artifacts/results.npz) contains test labels and averaged probabilities, validation labels and per-view probabilities, plus ten example tensors. The first test example of each morphology was used, including mistakes.

## Data credit

W. Henry Leung and Jo Bovy, [Galaxy10 DECaLS, v1](https://doi.org/10.5281/zenodo.10845026), Zenodo, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Images originate from the DESI Legacy Imaging Surveys and annotations from Galaxy Zoo volunteers. This project uses the duplicate-removed version, subsets the labels, resizes images to 96 × 96 and applies rotations and reflections. Class names are shortened and translated in the demo. The full HDF5 file remains on Zenodo.

Project by Louis Marque.


