# CSE 4502

Quick-reference guide mapping every  assignment and project notebook to its dataset, model architectures, Keras/Scikit-Learn layers, callbacks, and key implementation patterns. Use `Ctrl + F` (or `Cmd + F`) to jump straight to any method or concept.

---

##  Quick Assignment & Topic Lookup

| Notebook / Assignment | Dataset & Task | Core Models & Techniques | Key Classes, Layers & Functions |
| :--- | :--- | :--- | :--- |
| **HW4** (`Programming Assignment 4`) | **Fashion-MNIST** ($28 \times 28$ grayscale, 10 classes) — Multiclass classification | Baseline MLP, **PCA dimensionality reduction** (95% variance $\rightarrow$ 187 features), **Keras Tuner** hyperparameter search | `PCA(n_components=0.95)`, `to_categorical`, `Dense`, `kt.RandomSearch`, `EarlyStopping(patience=10)` |
| **HW5** | **Fashion-MNIST** ($28 \times 28 \times 1$, 10 classes) — CNN classification (>93.5% target) | Deep **ConvNet** from scratch, padding, BatchNorm, Dropout, `nadam` optimizer | `Conv2D`, `BatchNormalization`, `Dropout`, `MaxPooling2D`, `build_model()`, `nadam` |
| **HW6** | **CelebA** ($218 \times 178 \times 3$, 2 classes: male/female) — Binary image classification (~94% target) | ConvNet from scratch + Data Augmentation + Dropout; **VGG16** fast feature extraction & fine-tuning | `image_dataset_from_directory`, `Rescaling(1./255)`, `RandomFlip`, `RandomRotation`, `RandomZoom`, `ModelCheckpoint`, `VGG16` |
| **HW7** | **IMDB Reviews** (Raw text, 2 classes: pos/neg) — Sentiment classification & embedding evaluation | Pre-trained **GloVe** embeddings (`glove.6B`), custom embedding separation metric, Dense vs. **LSTM** embeddings, **LSTM + Conv1D** classifier | `Embedding`, `LSTM`, `Conv1D`, `Dropout` |
| **HW8** | **MNIST** ($28 \times 28 \times 1$, 10 classes) — Semi-supervised learning (100 labels, >92.5% target) | **Convolutional Autoencoder** (`Conv2D` encoder + `Conv2DTranspose` decoder), **K-Means** clustering on latent vectors, percentile label propagation, **Y-network** dual-input CNN | `Conv2DTranspose`, `Reshape`, `K.int_shape`, `KMeans(n_clusters=100)`, `np.percentile`, `layers.concatenate` |
| **Final Project** (`cards`) | **Playing Cards** ($160 \times 160 \times 3$, 52 classes) — Multi-class image classification | 5-Block Deep **ConvNet** with data augmentation, L2 regularization, mixed precision (`mixed_float16`), `tf.data` caching/prefetching | `mixed_precision.set_global_policy`, `RandomContrast`, `regularizers.l2(1e-4)`, `sparse_categorical_crossentropy`, `AUTOTUNE` |

---

##  Notebook Breakdown & Code Reference

### 1. HW4 — PCA & Hyperparameter Tuning with Keras Tuner
* **Dataset & Preprocessing:**
  * Loads `tf.keras.datasets.fashion_mnist` ($60,000$ train / $10,000$ test, reshaped to `(N, 784)`, scaled by `/ 255`, labels one-hot encoded with `to_categorical`).
  * Validation split: First `5,000` samples (`X_train_full[:5000]`).
* **Key Implementations Inside:**
  * **Baseline MLP:** `Dense(64, activation='relu')` $\rightarrow$ `Dense(10, activation='softmax')`, compiled with `rmsprop` and `categorical_crossentropy` (`test_acc`: ~`0.8677`).
  * **PCA Reduction:** `PCA(n_components=0.95)` reduces 784 pixels down to **187 components**, improving MLP accuracy to ~`0.8826` due to noise reduction.
  * **Keras Tuner (`kt.RandomSearch`):** Defines `build_model(hp)` tuning `n_hidden` ($1$–$3$), `n_neurons` ($200$–$500$), `learning_rate` ($10^{-4}$–$10^{-2}$, log sampling), and `optimizer` (`sgd` vs. `adam`) with `EarlyStopping(patience=10)` (`test_acc`: ~`0.8866`).

### 2. HW5 — Deep ConvNet on Fashion-MNIST
* **Dataset & Goal:** Fashion-MNIST ($28 \times 28$ grayscale), targeting **>93.5% test accuracy** (evaluated once on test set).
* **Key Implementations Inside:**
  * Helper visualization functions: `plot_digit()` and `plot_digits(instances, images_per_row=10)`.
  * CNN architecture inside `build_model()` using `Conv2D` with padding, `BatchNormalization`, `Dropout`, and `nadam` optimizer.

### 3. HW6 — Transfer Learning & Fine-Tuning on CelebA
* **Dataset & Setup:**
  * Custom directory structure (`hw6/train`, `hw6/validation`, `hw6/test` with `male/` and `female/` subfolders; $2,000$ train / $1,000$ val / $1,000$ test images of size `(218, 178)`).
  * Loaded via `image_dataset_from_directory(..., image_size=(218, 178), batch_size=32)`.
* **Key Implementations Inside:**
  * **Part 1 (ConvNet from Scratch, Ch. 8.2):** `keras.Input(shape=(218, 178, 3))` $\rightarrow$ `Rescaling(1./255)` $\rightarrow$ 5 stacked `Conv2D` (`32, 64, 128, 256, 256`) + `MaxPooling2D` blocks $\rightarrow$ `Flatten()` $\rightarrow$ `Dense(1, activation="sigmoid")` with `binary_crossentropy` (`test_acc`: `0.935`).
  * **Data Augmentation:** `Sequential([RandomFlip("horizontal
