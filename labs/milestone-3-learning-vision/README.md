# Milestone 3 · Learning-Based Vision (Labs 10–11)

[← all labs](../README.md)

From nearest neighbours to linear classifiers, MLPs, CNNs and transfer learning on CIFAR-10 and
`tf_flowers`, with the diagnosis (overfitting, learning rate, confusion) done at each step.

![Learned linear-classifier templates for the 10 CIFAR-10 classes](docs/templates.png)

| Lab | Notebook | What it does | Key result (validation accuracy) |
|---|---|---|---|
| 10 | [lab10-classifiers-knn-to-mlp](lab10-classifiers-knn-to-mlp.ipynb) | kNN with k search, softmax linear classifier and its templates, learning-rate clinic, confusion matrix, two-layer MLP | kNN **27.1%** → softmax **36.1%** → MLP **43.7%** |
| 11 | [lab11-cnns-and-transfer-learning](lab11-cnns-and-transfer-learning.ipynb) | Small CNN, overfitting diagnosis, MLP vs CNN, data augmentation, MobileNetV2 transfer learning vs scratch on 200 images | CNN **71.2%**; + augmentation **76.5%**; transfer learning on 200 images **76.3%** vs scratch **29.4%** |

## How to run

Both labs need TensorFlow; a GPU (e.g. Google Colab) makes Lab 11 practical.

```bash
pip install tensorflow tensorflow-datasets scikit-learn matplotlib jupyter
jupyter notebook
```

Lab 10's notebook keeps the outputs of the original run. Lab 11 was submitted as screenshots, so its
notebook was rebuilt from them: the code is complete, and the results of the original run are quoted under each task.

## What I learned

- Learned linear templates look like blurry class averages (a reddish car, a green frog), which shows how little a linear model can represent.
- Learning rate is the first thing to check: 1e-5 barely moves, 10 diverges.
- A CNN beats an MLP with *fewer* parameters because of locality and weight sharing.
- The first CNN overfit after 3 epochs (train 97%, val 71%). Augmentation closed most of that gap.
- With only 200 images, pretrained features are everything: 76% vs 29% from scratch.
