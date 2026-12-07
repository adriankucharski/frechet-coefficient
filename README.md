# Frechet Coefficient

Frechet Coefficient is a Python package for calculating various similarity metrics between images, including Frechet Distance, Frechet Coefficient, and Hellinger Distance. It leverages pre-trained models from TensorFlow's Keras applications and Torchvision to extract features from images.

## Table of Contents

- [Installation](#installation)
- [Usage](#usage)
- [Numerical notes](#numerical-notes)
- [Features](#features)
- [Running the tests](#running-the-tests)
- [Changelog](#changelog)
- [Citation](#citation)
- [License](#license)

## Installation

To install the package, use the following command:

```sh
pip install frechet-coefficient # if you have TensorFlow or PyTorch
```

```sh
pip install frechet-coefficient[tensorflow] # for TensorFlow support
```

```sh
pip install frechet-coefficient[torch] # for PyTorch support
```

Requirements:
- Python 3.11-3.15
- numpy >= 2.0.0 (NumPy 1.x is no longer supported since 2.1.0)
- TensorFlow >= 2.18.0 (the first release built for NumPy 2) OR PyTorch >= 2.15.0 with Torchvision >= 0.29.2
- imageio >= 2.29.0

One of TensorFlow or PyTorch must be installed: the package checks for them on import.

Backend support by Python version:
- TensorFlow supports Python up to 3.14 (Python 3.14 needs TensorFlow >= 2.22.0) and has no Python 3.15 wheels yet. On Python 3.15 use the PyTorch backend.
- PyTorch >= 2.15.0 covers all supported Python versions (3.11-3.15) from PyPI.


## Usage

You can use the command-line interface (CLI) to calculate similarity metrics between two directories of images.

```sh
frechet-coefficient <path_to_directory1> <path_to_directory2> --metric <metric> [options]
```

Remember to use enough images to get a meaningful result. If your datasets are small, consider using `--random_patches` argument to calculate metrics on random patches of images.

### Positional Arguments
- `dir1`: Path to the first directory of images.
- `dir2`: Path to the second directory of images.

### Options

- `--metric`: Metric to calculate: `fd`, `fc` or `hd` (default: `fc`).
- `--model`: Pre-trained model used as feature extractor: `inceptionv3`, `resnet50v2`, `xception`, `densenet201`, `convnexttiny`, `efficientnetv2s`, `dinov2` (default: `inceptionv3`; see [Models](#models) for availability per backend).
- `--batch_size`: Batch size for feature extraction (default: 4).
- `--num_of_images`: Number of images to load from each directory (default: all).
- `--as_gray`: Load images as grayscale.
- `--random_patches`: Calculate metrics on random patches of images.
- `--patch_size`: Size of the random patches (default: 128; used with `--random_patches`).
- `--num_of_patch`: Number of random patches to extract (default: 2048; used with `--random_patches`).
- `--verbose`: Verbosity level: 0, 1 or 2 (default: 0).

### Example CLI Commands

To calculate the Frechet Distance between two sets of images, use the following command:
```sh
frechet-coefficient images/set1 images/set2 --metric fd
```

To calculate the Frechet Coefficient between two sets of images using the InceptionV3 model, use the following command:
```sh
frechet-coefficient images/set1 images/set2 --metric fc --model inceptionv3
```

To calculate the Hellinger Distance between two sets of images using random patches, use the following command:
```sh
frechet-coefficient images/set1 images/set2 --metric hd --random_patches --patch_size 128 --num_of_patch 10000
```

### Python Code

You can also use python code to calculate similarity metrics between two sets of images.

```python
import numpy as np
from typing import List
from frechet_coefficient import ImageSimilarityMetrics, load_images

# Initialize the ImageSimilarityMetrics class
ism = ImageSimilarityMetrics(model='inceptionv3', verbose=0)

images_1: List[np.ndarray] = load_images(path=...) # shape: (num_of_images, height, width, channels)
images_2: List[np.ndarray] = load_images(path=...) # shape: (num_of_images, height, width, channels)

# Calculate Frechet Distance
fd = ism.calculate_frechet_distance(images_1, images_2, batch_size=4)
# Calculate Frechet Coefficient
fc = ism.calculate_frechet_coefficient(images_1, images_2, batch_size=4)
# Calculate Hellinger Distance
hd = ism.calculate_hellinger_distance(images_1, images_2, batch_size=4)

# Calculate means vectors and covariance matrices
mean_1, cov_1 = ism.derive_mean_cov(images_1, batch_size=4)
mean_2, cov_2 = ism.derive_mean_cov(images_2, batch_size=4)

# Calculate metrics using mean vectors and covariance matrices
fd = ism.calculate_fd_with_mean_cov(mean_1, cov_1, mean_2, cov_2)
fc = ism.calculate_fc_with_mean_cov(mean_1, cov_1, mean_2, cov_2)
hd = ism.calculate_hd_with_mean_cov(mean_1, cov_1, mean_2, cov_2)

# Or extract the feature vectors first
features_1 = ism.derive_features(images_1, batch_size=4)  # shape: (num_of_images, feature_size)
mean_1, cov_1 = ism.derive_mean_cov_from_features(features_1)
```

The metric functions also work directly on your own feature vectors (any extractor, e.g. hand-crafted or 3D features):

```python
import numpy as np
from frechet_coefficient import calculate_mean_cov, frechet_coefficient, frechet_distance, hellinger_distance

features_1 = np.load("features_1.npy")  # shape: (num_of_samples, num_of_features)
features_2 = np.load("features_2.npy")

mean_1, cov_1 = calculate_mean_cov(features_1)
mean_2, cov_2 = calculate_mean_cov(features_2)

fc = frechet_coefficient(mean_1, cov_1, mean_2, cov_2)  # Python float in [0, 1]
fd = frechet_distance(mean_1, cov_1, mean_2, cov_2)
hd = hellinger_distance(mean_1, cov_1, mean_2, cov_2)
```

You can also calculate similarity metrics between two sets of images using random patches.

```python
import numpy as np
from typing import List
from frechet_coefficient import ImageSimilarityMetrics, crop_random_patches, load_images

# Initialize the ImageSimilarityMetrics class
ism = ImageSimilarityMetrics(model='inceptionv3', verbose=0)

images_1: List[np.ndarray] = load_images(path=...) # shape: (num_of_images, height, width, channels)
images_2: List[np.ndarray] = load_images(path=...) # shape: (num_of_images, height, width, channels)

# Crop random patches from images
images_1_patches = crop_random_patches(images_1, size=(128, 128), num_of_patch=10000)
images_2_patches = crop_random_patches(images_2, size=(128, 128), num_of_patch=10000)

# Calculate Frechet Distance
fd = ism.calculate_frechet_distance(images_1_patches, images_2_patches, batch_size=4)
# Calculate Frechet Coefficient
fc = ism.calculate_frechet_coefficient(images_1_patches, images_2_patches, batch_size=4)
# Calculate Hellinger Distance
hd = ism.calculate_hellinger_distance(images_1_patches, images_2_patches, batch_size=4)
```


### Metrics

- `fd`: Frechet Distance (with InceptionV3 model is equivalent to FID)
- `fc`: Frechet Coefficient
- `hd`: Hellinger Distance

The Hellinger Distance is numerically unstable for small datasets. The main reason is poorly estimated covariance matrices and calculating determinant of a large matrix (e.g. 768x768) might lead to numerical instability.
To mitigate this issue, you can use the `--random_patches` argument to calculate metrics on random patches of images with a very high number of patches (e.g., 50000).
See [Numerical notes](#numerical-notes) for the exact formulas.

### Models

|      Model      | Input size | Output size | Parameters |                        Keras Applications                       |                                  Torchvision                                 |
|:---------------:|:----------:|:-----------:|:----------:|:---------------------------------------------------------------:|:----------------------------------------------------------------------------:|
|   InceptionV3   |   299x299  |     2048    |    23.9M   |  [inceptionv3](https://keras.io/api/applications/inceptionv3/)  |      [inception](https://pytorch.org/vision/0.20/models/inception.html)      |
|    ResNet50v2   |   224x224  |     2048    |    25.6M   |       [resnet](https://keras.io/api/applications/resnet/)       |                           not available in PyTorch                           |
|     Xception    |   224x224  |     2048    |    22.9M   |     [xception](https://keras.io/api/applications/xception/)     |                           not available in PyTorch                           |
|   DenseNet201   |   224x224  |     1920    |    20.2M   |     [densenet](https://keras.io/api/applications/densenet/)     |       [densenet](https://pytorch.org/vision/0.20/models/densenet.html)       |
|   ConvNeXtTiny  |   224x224  |     768     |    28.6M   |     [convnext](https://keras.io/api/applications/convnext/)     |       [convnext](https://pytorch.org/vision/0.20/models/convnext.html)       |
| EfficientNetV2S |   384x384  |     1280    |    21.6M   | [efficientnet](https://keras.io/api/applications/efficientnet/) | [efficientnetv2](https://pytorch.org/vision/0.20/models/efficientnetv2.html) |
|    DINOv2-S     |   224x224  |     384     |    21.0M   |                           not available                         |       [dinov2](https://huggingface.co/docs/transformers/model_doc/dinov2)    |

### PyTorch 
To set PyTorch device, use the following code:
```python
import os
os.environ["FRECHET_COEFFICIENT_DEVICE_TORCH"] = "cuda" # or "cpu"

# import the package after setting the device
```

## Numerical notes

Each set of feature vectors is summarised by its mean $\mu$ and covariance $\Sigma$ (`calculate_mean_cov`), and $k$ is the feature dimension. With $\Delta\mu = \mu_1 - \mu_2$ and $\bar\Sigma = \tfrac{1}{2}(\Sigma_1 + \Sigma_2)$:

$$
\mathrm{FC} = \frac{2\,\operatorname{tr}\big((\Sigma_1 \Sigma_2)^{1/2}\big)}{\operatorname{tr}\Sigma_1 + \operatorname{tr}\Sigma_2}\;\exp\!\Big(-\frac{\Delta\mu^{\top}\,\bar\Sigma^{+}\,\Delta\mu}{2k}\Big)
$$

$$
\mathrm{FD} = \lVert\Delta\mu\rVert^2 + \operatorname{tr}\Sigma_1 + \operatorname{tr}\Sigma_2 - 2\,\operatorname{tr}\big((\Sigma_1 \Sigma_2)^{1/2}\big)
$$

$\operatorname{tr}\big((\Sigma_1\Sigma_2)^{1/2}\big)$ is computed as the sum of the square roots of the eigenvalues of $\Sigma_1\Sigma_2$.

`hellinger_distance` returns one minus the Bhattacharyya coefficient of the two Gaussians, i.e. the squared Hellinger distance (with $10^{-7}$ added to the denominator for stability):

$$
\mathrm{HD} = 1 - \frac{\det(\Sigma_1)^{1/4}\det(\Sigma_2)^{1/4}}{\det(\bar\Sigma)^{1/2}}\;\exp\!\Big(-\tfrac{1}{8}\,\Delta\mu^{\top}\,\bar\Sigma^{+}\,\Delta\mu\Big)
$$

- $\bar\Sigma^{+}$ is a pseudo-inverse with a relative cutoff of $10^{-10}$: eigenvalues below $10^{-10}$ times the largest are treated as zero. FC and HD therefore stay finite, and FC stays within $[0, 1]$, also when there are fewer samples than feature dimensions.
- With fewer samples than features the covariances are singular. A mean shift outside the span of the sample covariances is then not seen by the mean term, and the determinants in HD are (numerically) zero, so HD returns 1.
- For reliable estimates use more samples than feature dimensions, or reduce the dimension first (e.g. PCA fitted on the real features, or random patches as above).

## Features

- Calculate Frechet Distance, Frechet Coefficient, and Hellinger Distance between two sets of images.
- Support for multiple pre-trained models.
- Option to calculate metrics on random patches of images.
- Metric functions usable on any precomputed feature vectors.

## Running the tests

The numerical regression tests need numpy and either TensorFlow or PyTorch, but no model weights:

```sh
PYTHONPATH=src python -m unittest discover -s tests -p "metrics_numerics_test.py"
```

The full test suite (`python -m unittest discover tests "*_test.py"`) also downloads the pre-trained models.

## Changelog

- **2.2.0**
  - Dropped Python 3.10 (end of life in October 2026). Added Python 3.14 and 3.15 (Python 3.15 with the PyTorch backend only).
  - PyTorch >= 2.15.0 with Torchvision >= 0.29.2 is required for the PyTorch backend.
  - Fixed an invalid escape sequence in the `frechet_distance` docstring (SyntaxWarning on Python 3.12+).
- **2.1.0**
  - NumPy 2.x is required (`numpy>=2.0.0`). TensorFlow >= 2.18.0 or PyTorch >= 2.3.0 with Torchvision >= 0.18.0.
  - The mean term of the Frechet Coefficient and the Hellinger Distance uses a pseudo-inverse with a relative cutoff of 1e-10. With fewer samples than feature dimensions it could previously return 0 or inf; it is now finite and FC stays within [0, 1]. Results for well-conditioned covariances (more samples than features) are unchanged.
  - `frechet_coefficient` and `hellinger_distance` return Python floats.
  - New numerical regression tests (`tests/metrics_numerics_test.py`).
- **2.0.14** – Fixed the scaling of the Mahalanobis term in the Hellinger Distance (multiplied by 1/8 instead of divided by 1/8).
- **2.0.9** – Added DINOv2 (PyTorch only).
- **2.0.0** – Added PyTorch support.

## Citation

If you use this package in your research, please consider citing the following paper:

```
@article{KUCHARSKI2025129422,
title = {Towards improved evaluation of generative neural networks: The Fréchet Coefficient},
journal = {Neurocomputing},
pages = {129422},
year = {2025},
issn = {0925-2312},
doi = {https://doi.org/10.1016/j.neucom.2025.129422},
url = {https://www.sciencedirect.com/science/article/pii/S0925231225000943},
author = {Adrian Kucharski and Anna Fabijańska},
keywords = {Generative adversarial networks, Performance evaluation, Metric, Fréchet Coefficient, Fréchet Inception Distance},
abstract = {Generative adversarial networks (GANs) have shown remarkable capabilities for synthesizing realistic images and movies. However, evaluating the performance of GANs remains a challenging task. Specifically, existing metrics dedicated to this task, such as the Fréchet Inception Distance (FID), lack interpretability since they provide scores that are not bound to any range. This paper introduces the Fréchet Coefficient (FC), the novel metric that addresses the challenge by providing a clear performance score between 0 and 1, thus making interpreting and comparing results easier. Also, FC can use any convolutional neural network as a feature extractor, offering flexibility and potential for customization. We evaluate the performance of FC and benchmark it against FID on five diverse image datasets within the image-to-image translation framework. These datasets include medical, natural scene, and face images where GANs are tasked with synthesizing images from semantic segmentation maps. We also test FC’s performance under various image distortions. Experimental results demonstrate that FC is a reliable metric for evaluating GAN performance. It consistently outperforms FID regarding interpretability, making it a valuable tool for researchers and practitioners working with GANs.}
}
```

## License

This project is licensed under the MIT License. See the [`LICENSE`](LICENSE) file for details.
