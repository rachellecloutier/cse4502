# CSE 4502

Quick-reference guide mapping every post-midterm assignment, quiz, and project notebook to its dataset, model architectures, Keras/Scikit-Learn layers, callbacks, and key implementation patterns. Use `Ctrl + F` (or `Cmd + F`) to jump straight to any method or concept.

---

##  Quick Assignment & Topic Lookup

| Notebook / Assignment | Dataset & Task | Core Models & Techniques | Key Classes, Layers & Functions |
| :--- | :--- | :--- | :--- |
| **HW4** (`hw4_2026_solution.ipynb`) | **Fashion-MNIST** ($28 \times 28$ grayscale, 10 classes) — Multiclass classification | Baseline MLP, **PCA dimensionality reduction** (95% variance $\rightarrow$ 187 features), **Keras Tuner** hyperparameter search | `PCA(n_components=0.95)`, `to_categorical`, `Dense`, `kt.RandomSearch`, `EarlyStopping(patience=10)` |
| **HW5** (`hw5_solution.ipynb`) | **Fashion-MNIST** ($28 \times 28 \times 1$, 10 classes) — CNN classification (>93.5% target) | Deep **ConvNet** from scratch, padding, BatchNorm, Dropout, `nadam` optimizer | `Conv2D`, `BatchNormalization`, `Dropout`, `MaxPooling2D`, `build_model()`, `nadam` |
| **HW6** (`hw6_2026_solution.ipynb`) | **CelebA** ($218 \times 178 \times 3$, 2 classes: male/female) — Binary image classification (~94% target) | ConvNet from scratch + Data Augmentation + Dropout; **VGG16** fast feature extraction & fine-tuning | `image_dataset_from_directory`, `Rescaling(1./255)`, `RandomFlip`, `RandomRotation`, `RandomZoom`, `ModelCheckpoint`, `VGG16` |
| **HW7** (`hw7_fall_2024_solution.ipynb`) | **IMDB Reviews** (Raw text, 2 classes: pos/neg) — Sentiment classification & embedding evaluation | Pre-trained **GloVe** embeddings (`glove.6B`), custom embedding separation metric, Dense vs. **LSTM** embeddings, **LSTM + Conv1D** classifier | `Embedding`, `LSTM`, `Conv1D`, `Dropout` |
| **HW8** (`hw8_2026_solution_final.ipynb`) | **MNIST** ($28 \times 28 \times 1$, 10 classes) — Semi-supervised learning (100 labels, >92.5% target) | **Convolutional Autoencoder** (`Conv2D` encoder + `Conv2DTranspose` decoder), **K-Means** clustering on latent vectors, percentile label propagation, **Y-network** dual-input CNN | `Conv2DTranspose`, `Reshape`, `K.int_shape`, `KMeans(n_clusters=100)`, `np.percentile`, `layers.concatenate` |
| **Quiz 8** (`quiz8.ipynb`) | **Playing Cards** ($160 \times 160 \times 3$, 52 classes) — Multi-class image classification | 5-Block Deep **ConvNet** with data augmentation, L2 regularization, mixed precision (`mixed_float16`), `tf.data` caching/prefetching | `mixed_precision.set_global_policy`, `RandomContrast`, `regularizers.l2(1e-4)`, `sparse_categorical_crossentropy`, `AUTOTUNE` |
| **Polygon Classifier** (Untitled/Latest `.ipynb`) | **Polygons** ($128 \times 128 \times 3$, 4 classes) — Multi-class shape classification | 4-Block **ConvNet** with built-in augmentation layers, BatchNorm, `ReduceLROnPlateau` learning rate scheduling | `create_polygon_model()`, `RandomRotation(0.1)`, `RandomZoom(0.1)`, `ReduceLROnPlateau`, `EarlyStopping(monitor='val_accuracy')` |

---

## Detailed Notebook Breakdown & Code Reference

### 1. HW4 — PCA & Hyperparameter Tuning with Keras Tuner (`hw4_2026_solution.ipynb`)
* **Dataset & Preprocessing:**
  * Loads `tf.keras.datasets.fashion_mnist` ($60,000$ train / $10,000$ test, reshaped to `(N, 784)`, scaled by `/ 255`, labels one-hot encoded with `to_categorical`).
  * Validation split: First `5,000` samples (`X_train_full[:5000]`).
* **Key Implementations Inside:**
  * **Baseline MLP:** `Dense(64, activation='relu')` $\rightarrow$ `Dense(10, activation='softmax')`, compiled with `rmsprop` and `categorical_crossentropy` (`test_acc`: ~`0.8677`).
  * **PCA Reduction:** `PCA(n_components=0.95)` reduces 784 pixels down to **187 components**, improving MLP accuracy to ~`0.8826` due to noise reduction.
  * **Keras Tuner (`kt.RandomSearch`):** Defines `build_model(hp)` tuning `n_hidden` ($1$–$3$), `n_neurons` ($200$–$500$), `learning_rate` ($10^{-4}$–$10^{-2}$, log sampling), and `optimizer` (`sgd` vs. `adam`) with `EarlyStopping(patience=10)` (`test_acc`: ~`0.8866`).[cite: 1]

### 2. HW5 — Deep ConvNet on Fashion-MNIST (`hw5_solution.ipynb`)
* **Dataset & Goal:** Fashion-MNIST ($28 \times 28$ grayscale), targeting **>93.5% test accuracy** (evaluated once on test set).
* **Key Implementations Inside:**
  * Helper visualization functions: `plot_digit()` and `plot_digits(instances, images_per_row=10)`.
  * CNN architecture inside `build_model()` using `Conv2D` with padding, `BatchNormalization`, `Dropout`, and `nadam` optimizer.[cite: 2]

### 3. HW6 — Transfer Learning & Fine-Tuning on CelebA (`hw6_2026_solution.ipynb`)
* **Dataset & Setup:**
  * Custom directory structure (`hw6/train`, `hw6/validation`, `hw6/test` with `male/` and `female/` subfolders; $2,000$ train / $1,000$ val / $1,000$ test images of size `(218, 178)`).
  * Loaded via `image_dataset_from_directory(..., image_size=(218, 178), batch_size=32)`.
* **Key Implementations Inside:**
  * **Part 1 (ConvNet from Scratch, Ch. 8.2):** `keras.Input(shape=(218, 178, 3))` $\rightarrow$ `Rescaling(1./255)` $\rightarrow$ 5 stacked `Conv2D` (`32, 64, 128, 256, 256`) + `MaxPooling2D` blocks $\rightarrow$ `Flatten()` $\rightarrow$ `Dense(1, activation="sigmoid")` with `binary_crossentropy` (`test_acc`: `0.935`).
  * **Data Augmentation:** `Sequential([RandomFlip("horizontal"), RandomRotation(0.1), RandomZoom(0.2)])` + `Dropout` to combat overfitting.
  * **Part 2 (VGG16, Ch. 8.3.1 & 8.3.2):** Fast feature extraction without augmentation, followed by fine-tuning top convolutional blocks to reach ~94% accuracy.
  * **Callbacks & Plots:** `ModelCheckpoint(filepath="convnet_from_scratch.keras", save_best_only=True, monitor="val_loss")` and `matplotlib` accuracy/loss curves.[cite: 3]

### 4. HW7 — NLP Word Embeddings & Sequence Models on IMDB (`hw7_fall_2024_solution.ipynb`)
* **Dataset & Setup:**
  * Raw IMDB movie reviews (`aclImdb_v1.tar.gz`), pre-trained GloVe vectors (`glove.6B.zip`), and `positive.txt` / `negative.txt` word lists (`L_pos`, `L_neg`).
* **Key Implementations Inside:**
  * **Embedding Quality Metric:** Custom function measuring intra-cluster closeness vs. inter-cluster separation between `L_pos` and `L_neg` in embedding space.
  * **Three Embedding Comparisons:**
    1. Frozen pre-trained **GloVe** embedding.
    2. **Dense embedding** (GloVe initialized + jointly trained with a Dense classifier).
    3. **LSTM embedding** (GloVe initialized + jointly trained with an LSTM classifier).
  * **Final Classifier:** Stacks an `LSTM` layer + `Conv1D` layer + `Dropout` using the best embedding to hit **>90% test accuracy**.[cite: 4]

### 5. HW8 — Autoencoders, Clustering & Semi-Supervised Learning on MNIST (`hw8_2026_solution_final.ipynb`)
* **Dataset & Goal:** MNIST ($28 \times 28 \times 1$, `55,000` train / `5,000` val / `10,000` test), achieving **>92.5% test accuracy** while manually labeling **only 100 images**.
* **Key Implementations Inside:**
  * **Convolutional Autoencoder (`latent_dim = 64`):**
    * **Encoder:** `Input(28, 28, 1)` $\rightarrow$ `Dropout(0.5)` $\rightarrow$ `Conv2D(32, strides=2)` $\rightarrow$ `Conv2D(64, strides=2)` $\rightarrow$ `Flatten()` $\rightarrow$ `Dense(64, name='latent_vector')`.
    * **Decoder:** `Input(64)` $\rightarrow$ `Dense(3136)` $\rightarrow$ `Reshape((7, 7, 64))` $\rightarrow$ `Conv2DTranspose(64, strides=2)` $\rightarrow$ `Conv2DTranspose(32, strides=2)` $\rightarrow$ `Conv2DTranspose(1, activation='sigmoid')`.
    * Compiled with `loss='mse'`, `optimizer='adam'`, and `EarlyStopping(patience=20, restore_best_weights=True)`.
  * **K-Means & Label Propagation:**
    * Runs `KMeans(n_clusters=100)` on `x_train_encoded` (`(55000, 64)`) to pick the 100 closest representative digits (`np.argmin(x_digits_dist, axis=0)`).
    * Plots distance-to-centroid percentiles and propagates labels to the closest `percentile_closest = 50`% of samples in each cluster (`27,530` labeled samples).
  * **Dual-Branch Y-Network CNN:** Two identical `Conv2D` + `BatchNormalization` + `MaxPooling2D` + `Dropout` branches merged via `layers.concatenate([x, y])` $\rightarrow$ `Dense(512)` $\rightarrow$ `Dense(64)` $\rightarrow$ `Dense(10, activation='softmax')`.[cite: 5]

### 6. Quiz 8 — 52-Class Playing Card Classifier (`quiz8.ipynb`)
* **Dataset & Pipeline:**
  * `cards` dataset (`train`: `7,509` images, `valid`: `260`, `test`: `260`, `52` classes, resized to `(160, 160)`, `batch_size=64`).
  * Optimized `tf.data` pipeline: `.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)`.
* **Key Implementations Inside:**
  * **Mixed Precision:** `mixed_precision.set_global_policy("mixed_float16")` with `dtype="float32"` on the final `Dense(52, activation="softmax")` output layer.
  * **Architecture:** 5 convolutional blocks (`32` $\rightarrow$ `64` $\rightarrow$ `128` $\rightarrow$ `256` $\rightarrow$ `512` filters, `use_bias=False` before `BatchNormalization()`, increasing `Dropout` from `0.15` to `0.35`) $\rightarrow$ `Dense(512, kernel_regularizer=regularizers.l2(1e-4))` $\rightarrow$ `Dropout(0.5)` $\rightarrow$ `Dense(52)`.
  * **Loss:** `sparse_categorical_crossentropy` (integer class labels) with `Adam(learning_rate=1.5e-3)`.[cite: 6]

### 7. Quiz 7 - Polygon Classifier — 4-Class Shape CNN
* **Dataset & Input:** RGB images of size `(128, 128, 3)` across **4 polygon classes** (integer-encoded labels).
* **Key Implementations Inside:**
  * **Architecture (`create_polygon_model()`):** `Input(128, 128, 3)` $\rightarrow$ `Rescaling(1./255)` $\rightarrow$ `RandomRotation(0.1)` $\rightarrow$ `RandomZoom(0.1)` $\rightarrow$ 4 blocks of `Conv2D(32/64/128/256, padding='same', activation='relu')` + `BatchNormalization()` + `MaxPooling2D((2, 2))` $\rightarrow$ `Flatten()` $\rightarrow$ `Dense(256, activation='relu')` $\rightarrow$ `Dropout(0.5)` $\rightarrow$ `Dense(4, activation='softmax')` (`4,585,924` total params).
  * **Training & Callbacks:** Compiled with `Adam(learning_rate=0.001)` and `sparse_categorical_crossentropy`; uses `EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)` paired with `ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-5)` (`epochs=30`, `batch_size=32`).[cite: 7]
