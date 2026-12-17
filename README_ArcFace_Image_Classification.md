# ArcFace Image Classification with PyTorch

**Author:** Hamza Nadeem Siddiqui  
**GitHub:** https://github.com/HamzaNadeem1999

A reproducible PyTorch project investigating angular-margin representation learning on MNIST and CIFAR-10. A compact convolutional backbone produces 128-dimensional embeddings; an ArcFace head applies an additive angular margin during training.

## Research questions
1. Can angular-margin training produce discriminative image embeddings?
2. How does performance differ between MNIST and CIFAR-10?
3. What do macro-F1 and confusion matrices reveal beyond overall accuracy?

## Project structure
- `ArcFace_Image_Classification_MNIST_CIFAR10.ipynb` — complete notebook, training, evaluation and visualisations.
- `requirements.txt` — Python dependencies.

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
jupyter lab
```
Open the notebook and run all cells. The dataset is downloaded automatically on first use. Set `DATASET = "MNIST"` or `"CIFAR10"` in the experiment cell. The default is MNIST for a quicker initial run.

## Method
- CNN feature extractor with adaptive average pooling.
- ArcFace angular-margin classification head.
- AdamW optimiser, fixed seed, train-time augmentation.
- Test accuracy, macro-F1, classification report and confusion matrix.
- Model checkpoint saved under `artifacts/`.

## Important implementation detail
The optimiser is constructed with `model.parameters()`, so it updates both the CNN backbone and ArcFace class weights. The original version optimised only the backbone, leaving the class prototypes untrained. The revised implementation also clamps cosine values for numerical stability and uses the standard piecewise ArcFace angular-margin formulation.

## Results and reproducibility
No performance numbers are hard-coded or claimed. Run the notebook to generate results on your machine, then record:
- dataset and number of epochs,
- hardware and PyTorch version,
- test accuracy and macro-F1,
- confusion matrix,
- random seed.

For a research-grade comparison, add a matched ordinary cross-entropy baseline, use a validation set for hyperparameter tuning, and repeat experiments across multiple seeds. A single run does not establish that ArcFace outperforms cross-entropy.

## References
- Deng et al. (2019). *ArcFace: Additive Angular Margin Loss for Deep Face Recognition*. CVPR.
- LeCun et al. (1998). *Gradient-Based Learning Applied to Document Recognition*.
- Krizhevsky (2009). *Learning Multiple Layers of Features from Tiny Images*.
