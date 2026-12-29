# 🫒 Olive Leaf Disease Detection

**Which decision?** From a photo of one olive leaf, help a farmer choose: *no treatment*, *check for a disease*, or *ask an expert*.

Project for the module **Foundations of Decision Theory (Deep Learning)**, class 3LBC-BI, Esprit School of Business.

**Team:** Eya Lassidi, Doua Benrhouma, Eya Askri, Yassine Ghouma

**Live demo:** https://olive-leaf-check.streamlit.app

## Results (same 522 test photos for all models)

| Model | Parameters | Accuracy | Macro F1 | 95% interval of F1 |
|---|---|---|---|---|
| ANN baseline | 6.42 M | 0.592 | 0.575 | 0.45 - 0.70 |
| ANN deep | 6.46 M | 0.625 | 0.607 | 0.48 - 0.73 |
| CNN 64 px (from scratch) | 0.50 M | 0.697 | 0.689 | 0.57 - 0.81 |
| CNN 128 px (from scratch) | 1.29 M | 0.651 | 0.623 | 0.46 - 0.79 |
| MobileNetV2 frozen | 2.26 M | 0.916 | 0.918 | 0.87 - 0.94 |
| **MobileNetV2 fine-tuned** | 2.26 M | **0.920** | **0.920** | 0.87 - 0.95 |

![comparison](reports/figures/comparison.png)

## Data

[Olive Leaf Image Dataset](https://www.kaggle.com/datasets/habibulbasher01644/olive-leaf-image-dataset) (Kaggle, uploaded by MD Habibul Basher Saikat, license on the page: CC0): 3400 leaf photos from Denizli, Turkey, in 3 classes (Healthy 1050, Aculus olearius 890, Peacock spot 1460).

The photos were created by Uğuz & Uysal, *Classification of olive leaf diseases using deep convolutional neural networks* ([original repository](https://github.com/sinanuguz/CNN_olive_dataset), without a license file). We use them for academic purposes and do not redistribute them.

**How to get the photos:** the notebooks download them with `kagglehub`. If this does not work, download the zip from the Kaggle page, name it `archive.zip` and put it in the `data/` folder.

What we did before training:
- removed **125 identical copies** (55 images were in both the original train and test folders);
- kept the photos of the **same leaf** in the same split, to avoid data leakage;
- final split: 2263 train / 490 validation / 522 test (`data/splits.csv`).

## Run it

**Google Colab:** open a notebook from the `notebooks/` folder, choose *Runtime > Change runtime type > GPU*, then *Run all*. The first cell clones the repository.

**On your computer** (Python 3.10+):
```bash
pip install -r requirements.txt
jupyter notebook            # run notebooks 01 to 05 in order
streamlit run app/app.py    # demo
```

## Content

| Path | Content |
|---|---|
| `notebooks/01_eda.ipynb` | exploration, cleaning, split |
| `notebooks/02_ann.ipynb` | ANN baseline and deep ANN |
| `notebooks/03_cnn.ipynb` | CNN from scratch, hyperparameters |
| `notebooks/04_transfer_learning.ipynb` | MobileNetV2: feature extraction and fine-tuning |
| `notebooks/05_results.ipynb` | comparison, threshold, Grad-CAM, errors |
| `src/` | data, models, training, evaluation, Grad-CAM, decision |
| `app/app.py` | Streamlit demo |

Main settings: seed 42, Adam, batch size 32, EarlyStopping, class weights. Small differences are possible between two computers.

## Limits

Photos from one region of Turkey, one leaf on a plain background, only 2 diseases. On the test set, 17 of the 349 diseased leaves are called "Healthy" with confidence. The tool does not replace an agricultural expert.

## Use of AI

Claude (Anthropic) was used to propose the topic, write the first version of the code and notebooks, and run the first training. _To complete by the team: what you checked, changed and added._
