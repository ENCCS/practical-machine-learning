# Unsupervised Learning (II): Anomaly Detection
:::{objectives}
- Explain what anomaly detection is and how it differs from clustering and classification.
- Understand the ideas behind statistical, distance-based, density-based, isolation-based, reconstruction-based, and memory-based methods.
- Apply representative anomaly detection algorithms to tabular data, including an autoencoder and a simplified PatchCore.
- Evaluate anomaly detection models when labels are available and when they are not.
- Explore real-world applications in science, engineering, and cybersecurity.
:::


:::{instructor-note}
- 20 min teaching/demonstration
- 20 min exercises (Penguins notebook and Wine notebook, sections 1-4)
- 20 min exercises (Wine notebook, sections 5-7)
:::


## Anomaly Detection

Over the last two episodes, we addressed key challenges of unsupervised learning in high-dimensional data. We first used **clustering** to discover natural groups in unlabeled observations, and then applied **dimensionality reduction** to simplify complex feature spaces and make structure easier to interpret.

In this episode, we shift focus from grouping typical patterns to detecting unusual ones. In many real-world settings, the most important observations are those that differ markedly from the majority. These observations are known as **anomalies**, **outliers**, or **rare events**.

**Anomaly detection** identifies observations that deviate from expected patterns, usually without labeled examples of the anomalies. A useful picture is an experienced quality inspector on a production line. After years of looking at normal products, something unfamiliar catches the inspector's eye immediately, even a defect type that the inspector could not name. Anomaly detection tries to formalize this instinct: **learn what normal looks like, and flag whatever does not fit**.


### Applications of Anomaly Detection

- **Scientific research**: rare astronomical events, unusual biological measurements, experimental errors.
- **Industrial monitoring**: equipment degradation, sensor failures, manufacturing defects.
- **Cybersecurity**: suspicious network activity and intrusion detection.
- **Finance**: fraud detection and risk monitoring.
- **Healthcare**: abnormal physiological measurements.


### Why Anomaly Detection Is Hard

Anomaly detection is difficult for two main reasons:

- Anomalies are **rare**, often less than 1% of the data. There are few examples to learn from, and a model that never flags anything can still reach a very high accuracy.
- Anomalies are **open-ended**. New failure modes appear over time, so a list of known anomaly types is never complete.

Common types of anomalies:

- **Point anomaly**: one unusual observation, for example a 40,000 USD card payment on an account that usually spends 50 USD.
- **Contextual anomaly**: a value that is abnormal only in its context, for example 30 °C in January but not in July.
- **Collective anomaly**: a group or sequence that is anomalous together, for example a flat-line segment in an ECG, or a burst of login attempts that indicates a password attack.


### How to train Anomaly Detection?

An anomaly detection model can be trained in three ways, depending on what we know about the training data:

- **Unsupervised**: the training data contains both normal samples and anomalies, but we do not know which is which. The model must be robust to anomalies in its training data.
- **Semi-supervised** (also called **novelty detection**): the training data contains **only normal samples**. The model learns normality and then scores new data.
- **Supervised**: labels for both normal samples and anomalies are available. This is ordinary classification, as in [Episode 5](./05-supervised-ML-classification.md). However, a classifier only learns the types of anomalies it was shown, so a new type of anomaly can easily be classified as normal. Labeled anomalies are therefore more often used to evaluate a model than to train it.

Whenever we can collect a clean set of normal samples, the semi-supervised setting is usually the most reliable. In the Wine notebook, the same methods lose much of their accuracy when only 8 anomalies are mixed into 88 training samples.


## Statistical Methods

These methods are usually the most interpretable starting point. They work best when the data is low-dimensional and the distribution of the normal samples is not too irregular.


### Z-score and Modified Z-score

The **z-score** is a simple rule for one feature at a time: values far from the mean, for example more than 3 standard deviations away, are suspicious.

Anomalies can distort the mean and the standard deviation that the z-score depends on. The **modified z-score** therefore uses the **median** and the **median absolute deviation (MAD)**, which are hardly affected by a few extreme values. A common rule is to flag values with a modified z-score above 3.5.

```python
import numpy as np


def modified_zscore(x, threshold=3.5):
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    # 0.6745 rescales MAD to be comparable to the standard deviation
    scores = 0.6745 * (x - med) / (mad + 1e-9)
    return np.abs(scores) > threshold, scores
```

For data with several features, we can calculate the modified z-score of each feature and use the largest one as the score of the sample. This is easy to explain ("the bill is unusually long"), but it cannot see a sample that has an unusual **combination** of normal values.


### Mahalanobis Distance (Elliptic Envelope)

The **Mahalanobis distance** extends the z-score to several correlated features. It measures the distance to the center of the data, taking into account that the features vary together. A sample can therefore be unusual even when each of its features alone looks normal.

`EllipticEnvelope` fits an ellipse to the most central part of the data (a robust estimate that ignores the most extreme samples) and uses the Mahalanobis distance as the anomaly score.

```python
from sklearn.covariance import EllipticEnvelope

ee = EllipticEnvelope(contamination=0.02, random_state=0)
labels = ee.fit_predict(X_scaled)  # -1 anomaly, 1 normal
scores = ee.mahalanobis(X_scaled)  # larger is more anomalous
```


### Gaussian Mixture Models (GMM)

The idea of GMM clustering is covered in [Episode 7: Clustering](./07-unsupervised-ML-clustering.md). For anomaly detection, we reuse the GMM as a **density model**: samples with a very low likelihood under the fitted mixture are treated as anomalies. Unlike a single ellipse, a GMM can describe normal data that consists of several groups.

```python
import numpy as np
from sklearn.mixture import GaussianMixture

gmm = GaussianMixture(n_components=4, covariance_type="full", random_state=0)
gmm.fit(X_scaled)
log_likelihood = gmm.score_samples(X_scaled)
threshold = np.percentile(log_likelihood, 2)
anomalies = log_likelihood < threshold
```


## Isolation, Density, and Boundary Methods

These methods avoid strict assumptions about the distribution of the data. Instead, they use random splits, neighborhoods, and decision boundaries. For tabular data, they are strong practical baselines.


### Isolation Forest

**Isolation Forest** is often the first method to try in practice. It does not model the normal data at all. Instead, it builds many random trees, each splitting the data at random features and random values. An anomaly is usually isolated after **only a few splits**, while a normal sample in a dense region needs many. The average number of splits is turned into the anomaly score.

```python
from sklearn.ensemble import IsolationForest

iso = IsolationForest(
    n_estimators=200,
    contamination=0.01,
    random_state=0,
)
iso.fit(X_scaled)
labels = iso.predict(X_scaled)         # -1 anomaly, 1 normal
scores = -iso.score_samples(X_scaled)  # larger is more anomalous
```

Because each split uses only one randomly chosen feature, Isolation Forest can struggle when an anomaly differs from normal data in only one of many features. In the Penguins notebook, it finds Gentoo penguins easily but misses some Chinstrap penguins, which differ from the normal Adelie penguins mainly in bill length.


### Local Outlier Factor (LOF)

**LOF** is designed for **local** anomalies. It compares the density around each sample with the density around its `n_neighbors` nearest neighbors. A sample that lies in a sparser region than its neighbors gets a high score, even if the data as a whole has dense and sparse regions.

```python
from sklearn.neighbors import LocalOutlierFactor

lof = LocalOutlierFactor(n_neighbors=20, contamination=0.02)
labels = lof.fit_predict(X_scaled)        # -1 anomaly, 1 normal
scores = -lof.negative_outlier_factor_    # larger is more anomalous
```

By default, LOF can only score the data it was fitted on. To score **new** data, for example a test set, use `LocalOutlierFactor(novelty=True)` and then `-lof.score_samples(X_new)`.


### One-Class SVM and kNN Distance

**One-Class SVM** learns a flexible boundary around the normal samples and flags samples outside that boundary. It can describe complex shapes, but it is sensitive to its hyperparameters and slow on large datasets. Because it tries to enclose *all* training samples, anomalies in the training data pull the boundary outwards. It works best on clean, normal training data.

```python
from sklearn.svm import OneClassSVM

ocsvm = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale")
ocsvm.fit(X_train_scaled)                  # ideally normal samples only
labels = ocsvm.predict(X_test_scaled)      # -1 anomaly, 1 normal
scores = -ocsvm.score_samples(X_test_scaled)
```

A simple companion baseline is the **kNN distance**: the anomaly score of a sample is its distance to its *k*-th nearest neighbor (or the average distance to its *k* nearest neighbors). Samples far away from all others get high scores. This idea is the core of PatchCore, which we discuss below.


### Comparing the Methods

The figure below shows the four methods on three synthetic datasets with added random anomalies. Blue points are flagged as anomalies, orange points are predicted as normal, and the black line is the learned decision boundary (LOF has no boundary, because by default it only scores the training data).

:::{figure} ./images/9-anomaly_detection_comparison.png
:align: center
:width: 100%

Anomaly predictions of Elliptic Envelope, Isolation Forest, Local Outlier Factor, and One-Class SVM on three synthetic datasets. The number in each panel is the computing time.
:::

Notice that Elliptic Envelope assumes a single elliptical group of normal samples. For the two clusters and the two moons, its ellipse also covers the empty space between the groups, so anomalies there are accepted as normal. The other methods can follow more complex shapes.

:::{callout} Code to reproduce the comparison figure
:class: dropdown

```python
import time, numpy as np, matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, make_moons
from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

c, rng = 0.08, np.random.RandomState(42)

datasets = {
    "Blob": make_blobs(300, centers=[[0,0]], cluster_std=0.7, random_state=42)[0],
    "2 Clusters": make_blobs(300, centers=[[2,2],[-2,-2]], cluster_std=0.7, random_state=42)[0],
    "2 Moons": 4*(make_moons(300, noise=0.05, random_state=42)[0]-[.5,.25]),
}

models = {
    "Elliptic Envelope": EllipticEnvelope(contamination=c, random_state=42),
    "Isolation Forest": IsolationForest(contamination=c, random_state=42),
    "One-Class SVM": OneClassSVM(nu=c, gamma="scale"),
    "Local Outlier Factor": LocalOutlierFactor(contamination=c),
}

xx, yy = np.meshgrid(np.linspace(-7,7,150), np.linspace(-7,7,150))
fig, ax = plt.subplots(3, 4, figsize=(12, 8))

for r, (ds, X) in enumerate(datasets.items()):
    X = np.vstack([X, rng.uniform(-6, 6, (25, 2))])

    for col, (name, model) in enumerate(models.items()):
        a = ax[r, col]
        t = time.time()

        y = model.fit_predict(X) if name == "Local Outlier Factor" else model.fit(X).predict(X)
        dt = time.time() - t

        if name != "Local Outlier Factor":
            Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
            a.contour(xx, yy, Z, levels=[0], colors="k", linewidths=1)

        colors = np.array(["#377eb8", "#ff7f00"])
        a.scatter(X[:,0], X[:,1], c=colors[(y+1)//2], s=10)

        a.text(.98, .02, f"{dt:.2f}s", transform=a.transAxes,
               ha="right", fontsize=8)

        if r == 0: a.set_title(name)
        if col == 0: a.set_ylabel(ds)
        a.set_xticks([]); a.set_yticks([])

plt.suptitle("Anomaly Detection Methods")
plt.tight_layout()
plt.show()
```
:::


## Deep Learning Methods

Neural networks become attractive when the data is large or complex, for example images, time series, or many correlated features. We look at two ideas: **reconstruction** with an autoencoder, and **comparison with a memory of normal samples** with PatchCore.


### Autoencoders and Reconstruction Error

An **autoencoder** is a neural network that is trained to reproduce its own input. It has three parts:

- The **encoder** compresses the input into a few numbers.
- The **bottleneck** (or **latent space**) holds this compressed description. It is deliberately smaller than the input, so the network cannot simply copy the data. It has to learn the main patterns.
- The **decoder** rebuilds the input from the compressed description.

The network is trained by minimizing the difference between the input *x* and its reconstruction *x̂*. No labels are needed, because the input itself is the target.

:::{figure} ./images/9-autoencoder-architecture.png
:align: center
:width: 80%
:::

**Why does this detect anomalies?** If the autoencoder is trained only on normal samples, it learns to rebuild normal patterns well. An anomaly does not follow these patterns, so it is rebuilt poorly. The **reconstruction error** is therefore the anomaly score:

:::{math}
\text{anomaly score}(x) = \frac{1}{d} \sum_{j=1}^{d} \left(x_j - \hat{x}_j\right)^2
:::

where *d* is the number of features. A useful extra: the error of each single feature shows **which features** the model could not rebuild, and therefore helps to explain why a sample was flagged.

```python
import torch
import torch.nn as nn


class Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim=3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 8),
            nn.ReLU(),
            nn.Linear(8, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 8),
            nn.ReLU(),
            nn.Linear(8, input_dim),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


# train on normal samples only
X_train = torch.tensor(X_train_scaled, dtype=torch.float32)
model = Autoencoder(input_dim=X_train.shape[1])
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()

for epoch in range(300):
    optimizer.zero_grad()
    loss = loss_fn(model(X_train), X_train)  # the target is the input itself
    loss.backward()
    optimizer.step()

# score new data
X_test = torch.tensor(X_test_scaled, dtype=torch.float32)
with torch.no_grad():
    errors = (model(X_test) - X_test) ** 2  # error per sample and feature
scores = errors.mean(dim=1)                 # larger is more anomalous
```

### PatchCore: Comparing with a Memory of Normal Samples

**PatchCore** ([Roth et al., 2022](https://arxiv.org/abs/2106.08265)) was developed to find defects in industrial products, but its central idea works for any kind of data: **store what normal looks like, and measure how far a new sample is from it**. In other words, PatchCore is a nearest-neighbor method in a well-chosen feature space.

PatchCore works in four steps:

1. **Describe each sample with a feature vector.** For tabular data, this is simply the row of standardized features. For complex data, a pretrained neural network can turn each sample into a feature vector.
2. **Build a memory bank.** The feature vectors of all **normal** training samples are stored in a memory bank.
3. **Reduce the memory bank with a coreset.** With many training samples, the memory bank becomes large and slow to search, and many stored samples are nearly identical. **Coreset sampling** keeps a small subset that still covers all normal patterns (see below).
4. **Score new samples.** For a new sample, PatchCore finds the distance to the **nearest** sample in the memory bank. If even the nearest normal sample is far away, the new sample is suspicious. Comparing the new sample with its nearest neighbor feature by feature shows *which features* make it unusual.

Note that "training" PatchCore does not involve gradient descent. It consists only of building the memory bank.

**Coreset sampling** uses a greedy farthest-point algorithm (also called *k-center greedy*):

1. Start with one randomly chosen normal sample.
2. For every sample, compute the distance to the nearest sample that has already been selected.
3. Add the sample with the **largest** of these distances, the one that is currently worst represented.
4. Repeat steps 2 and 3 until the memory bank has the desired size.

The result is a set of samples that is spread over the whole normal data, without many near-duplicates.

:::{figure} ./images/9-patchcore-memory-bank.png
:align: center
:width: 100%

PatchCore in three steps. (1) The normal training samples. (2) Coreset sampling keeps a small subset of the samples that still covers the whole normal region. (3) A new sample is scored by its distance *d* to the nearest sample in the memory bank. New normal samples are close to the memory bank, anomalies are far away.
:::

```python
import numpy as np
from sklearn.neighbors import NearestNeighbors


def select_coreset(X, ratio=0.5, seed=42):
    n_select = max(3, int(len(X) * ratio))
    selected = [np.random.default_rng(seed).integers(len(X))]
    distance = np.linalg.norm(X - X[selected[0]], axis=1)

    while len(selected) < n_select:
        farthest = int(distance.argmax())  # the worst represented sample
        selected.append(farthest)
        distance = np.minimum(distance, np.linalg.norm(X - X[farthest], axis=1))
    return selected


# 1. build the memory bank from normal training samples
memory_bank = X_train_scaled[select_coreset(X_train_scaled, ratio=0.5)]

# 2. score new samples: average distance to the 3 nearest samples in the memory bank
knn = NearestNeighbors(n_neighbors=3).fit(memory_bank)
distances, _ = knn.kneighbors(X_test_scaled)
scores = distances.mean(axis=1)  # larger is more anomalous
```

The original PatchCore uses the distance to the single nearest sample. Averaging over a few neighbors makes the score more stable on small datasets.

Practical notes:

- **The feature space is everything.** All features count equally in the distance, so they must be standardized, and irrelevant features add noise. In the Wine notebook, our simple version performs about as well as the autoencoder, but not better than Isolation Forest.
- **The memory bank must be clean.** An anomaly in the training data becomes part of "normal" and hides similar anomalies.
- **Memory size is a trade-off.** A larger memory bank covers normal variation better, but is slower and needs more memory.


## Evaluating Anomaly Detection Models

### When Labels Exist

Labels are rarely available for training, but often for a small evaluation set. Because anomalies are rare, **accuracy is misleading**: in the Penguins notebook, a detector that never flags anything is 93.6% accurate. Use these metrics instead:

- **Precision**: among the flagged samples, how many are true anomalies?
- **Recall**: among the true anomalies, how many did we flag?
- **F1-score**: a balance between precision and recall, for a chosen threshold.
- **ROC-AUC**: if we pick one random anomaly and one random normal sample, how often does the anomaly get the higher score? It does not depend on a threshold. A random detector scores 0.5.
- **PR-AUC** (average precision): summarizes precision and recall over all thresholds. A random detector scores the fraction of anomalies, so this metric is much stricter when anomalies are rare.

ROC-AUC can look optimistic for rare anomalies. In the Penguins notebook, One-Class SVM has a ROC-AUC of 0.91, but only 5 of the 10 penguins it ranks highest are true anomalies, and its PR-AUC is only 0.39.


### Choosing a Threshold

An anomaly score must be turned into a decision. There is no universally correct threshold: it depends on the cost of a missed anomaly compared with the cost of a false alarm.

- A **lower threshold** finds more anomalies (higher recall), but gives more false alarms (lower precision).
- A **higher threshold** gives fewer false alarms, but misses more anomalies.

In practice, the threshold is often set by an **alert budget**: how many samples can be checked by hand? For example, if a laboratory can re-check 10 bottles of wine per day, we flag the 10 wines with the highest score. A smoke detector faces the same trade-off: if it is too sensitive, it goes off every time someone makes toast; if it is not sensitive enough, it misses a real fire.


### When Labels Do Not Exist

Without labels, combine several indirect checks rather than relying on a single metric:

- **Score distribution and flagged fraction**: inspect the score histogram and check that the fraction of flagged samples is plausible for the domain.
- **Agreement across methods**: samples flagged by several different methods, for example Isolation Forest, LOF and Elliptic Envelope, are the best candidates to inspect first.
- **Stability**: retrain with different random seeds or data subsets; a reliable model gives a similar ranking.
- **Explanation**: compare the flagged samples with normal samples feature by feature, for example with the per-feature z-score, the reconstruction error of each feature, or the difference to the nearest normal sample. Do the differences make sense?
- **Expert review**: let domain experts inspect the highest-ranked samples.

If possible, insert synthetic anomalies or use known historical incidents as weak labels to test the models before using them in practice.


## Comparison of Methods

| Method | Type | Strengths | Limitations |
|---|---|---|---|
| Modified z-score | Statistical | Very simple and easy to explain | Looks at one feature at a time |
| Elliptic Envelope | Statistical | Uses correlations, robust to anomalies in the training data | Assumes one elliptical group of normal samples |
| GMM | Statistical (density) | Handles several groups of normal samples | Number of components must be chosen |
| Isolation Forest | Isolation-based | Fast, scalable, few assumptions | Can miss anomalies that differ in only one feature |
| LOF | Density-based | Finds local anomalies | Sensitive to `n_neighbors` and to anomalies in the training data |
| DBSCAN | Density-based | Marks noise points naturally ([Episode 7](./07-unsupervised-ML-clustering.md)) | Sensitive to `eps` and `min_samples` |
| One-Class SVM | Boundary-based | Flexible boundaries | Sensitive to hyperparameters and to anomalies in the training data, slow on large data |
| Autoencoder | Reconstruction-based | Handles large and complex data, explains per feature | Needs enough data, careful training, and clean training data |
| PatchCore | Memory-based (nearest neighbor) | Simple idea, no gradient training, explains per feature | Depends on a good feature space, memory and runtime grow with the memory bank |


## Exercises

:::{exercise} Finding unusual penguins

In this exercise (code examples are available in the [Jupyter Notebook](./jupyter-notebooks/9-ML-Anomaly-Detection-Penguins.ipynb)), we will
- Hide a few Gentoo and Chinstrap penguins among Adelie penguins, and try to find them without using the species labels.
- Compare the modified z-score with Elliptic Envelope, Isolation Forest, LOF, and One-Class SVM.
- Evaluate the detectors with precision, recall, ROC-AUC, and PR-AUC, and choose a threshold.
:::

:::{exercise} Finding unusual wines

In this exercise (code examples and solutions are available in the [Jupyter Notebook](./jupyter-notebooks/9-ML-Anomaly-Detection-Wine.ipynb)), we will
- Apply the same detectors to the Wine dataset, which has 13 features.
- Compare training on normal samples only with training on data that contains some anomalies.
- (Advanced) Build an autoencoder with PyTorch, and a simple version of PatchCore for tabular data.
- (Advanced) Compare all seven methods, and find out which features made a wine unusual.
:::


:::{keypoints}
- Anomaly detection finds rare or unusual observations, usually without labeled anomalies.

- Train on clean, normal data whenever possible. Anomalies in the training data can hide similar anomalies.
- Start with a simple baseline. Isolation Forest and Elliptic Envelope are often strong for tabular data.
- Autoencoders flag samples that they cannot rebuild well. PatchCore flags samples that are far from every stored normal sample.
- Accuracy is misleading for rare anomalies. Use precision, recall, and PR-AUC, and choose the threshold from the cost of false alarms and missed anomalies.
- No single anomaly detection method works best for every application.
:::


:::{seealso}
- [Novelty and Outlier Detection](https://scikit-learn.org/stable/modules/outlier_detection.html) in the scikit-learn documentation.
- Roth et al., [Towards Total Recall in Industrial Anomaly Detection](https://arxiv.org/abs/2106.08265), CVPR 2022: the PatchCore paper.
- [anomalib](https://github.com/open-edge-platform/anomalib): a library of anomaly detection methods for images, including PatchCore.
:::
