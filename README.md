# ArcFace Image Classification with PyTorch

A deep-learning project implementing **ArcFace (Additive Angular Margin Loss)** for image classification on the MNIST and CIFAR-10 datasets using PyTorch.

The project combines a Convolutional Neural Network (CNN) feature extractor with a custom ArcFace loss function to learn discriminative feature embeddings. By introducing an angular margin between classes, ArcFace encourages better separation of learned representations in the embedding space.

## Project Overview

Traditional classification models commonly use cross-entropy loss to distinguish between classes. This project explores an alternative approach using ArcFace, which introduces an additive angular margin to improve inter-class discrimination.

The implementation demonstrates how metric-learning principles can be incorporated into a conventional image-classification pipeline.

## Datasets

The project evaluates the implementation on two widely used benchmark datasets:

- **MNIST:** Handwritten grayscale digit images across 10 classes.
- **CIFAR-10:** Colour images across 10 object categories.

## Methodology

The implementation follows these main stages:

1. **Data preparation:** Load, preprocess and prepare MNIST and CIFAR-10 for model training and evaluation.
2. **Feature extraction:** Use a Convolutional Neural Network to learn image representations.
3. **Feature embeddings:** Transform extracted features into a lower-dimensional embedding space.
4. **ArcFace implementation:** Apply an additive angular margin to improve separation between class representations.
5. **Model training:** Optimise the CNN and ArcFace classification head through backpropagation.
6. **Evaluation:** Assess classification performance using test accuracy and the recorded experimental outputs.

## Technologies

- Python
- PyTorch
- NumPy
- Matplotlib
- Torchvision
- Jupyter Notebook


## Experimental Results

The notebook includes training and evaluation experiments for both MNIST and CIFAR-10, along with the corresponding recorded outputs.

Refer to the notebook's evaluation cells for the reported test accuracy and experimental results.

## Key Learning Outcomes

- Implementing custom loss functions in PyTorch.
- Understanding angular-margin-based classification.
- Learning discriminative image embeddings.
- Building and training CNN architectures.
- Applying metric-learning concepts to image classification.
- Evaluating deep-learning models on benchmark datasets.

## Future Improvements

- Compare ArcFace against conventional cross-entropy classification.
- Visualise learned embeddings using t-SNE or UMAP.
- Investigate performance under different angular-margin settings.
- Evaluate robustness and generalisation across datasets.

## Author

**Hamza Nadeem Siddiqui**

GitHub: [https://github.com/HamzaNadeem1999](https://github.com/HamzaNadeem1999)

---

*This repository is an implementation and experimental study of ArcFace-based image classification using PyTorch.*
