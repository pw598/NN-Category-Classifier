"""nnclassifier - hierarchical EmbeddingBag neural network for product categories.

Modules (* = identical to the NB repo's nbclassifier, apart from the package name)
    paths*       repo folders, timestamps, finding the latest model/evaluation
    bootstrap    installs NLTK and PyTorch on demand
    config       HyperParams (network + vectorizer), grid expansion, CV settings
    cleaning*    cleaning-method driven description cleaning (Cleaner)
    data*        SQL/file loading, blacklist, rare-path filter, dataset save/load
    vectorizers* TF-IDF / count vectorizers (incl. order-insensitive bigrams)
    hierarchy    path index and path scoring from the heads' logits (3 prediction modes)
    network      the EmbeddingBag network and CSR batching
    training     training loop: early stopping, LR schedule, epoch checkpoints
    checkpoint   crash-safe, size-split storage of training state and weights
    model        NNClassifier: vectorizer + path index + network
    folds*       ID-hash folds and sampling (shared with the NB repo)
    predict*     the prediction table shared by OOF and batch outputs
    crossval     checkpointed cross-validation / grid search
    evaluation*  confidence buckets and plots (+ training-history plot)
    artifacts    saving / loading model folders
    tracking*    optional MLflow logging

Submodules are imported explicitly (e.g. `from nnclassifier import data`), so
importing the package itself is cheap and does not import torch.
"""

__version__ = "1.0.0"
