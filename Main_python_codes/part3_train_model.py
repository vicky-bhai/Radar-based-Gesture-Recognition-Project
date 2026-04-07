"""
RD-03E Gesture Classification — Model Training
Part 3: 1D CNN + GRU hybrid for high accuracy time-series classification

Architecture rationale:
  • 1D CNN layers extract local temporal patterns (peaks, transitions)
  • GRU layer captures sequential dependencies over the full window
  • Dropout + BatchNorm prevent overfitting on small datasets
  • Label smoothing + class weighting handles imbalance

Usage:
    python part3_train_model.py

Requirements:
    pip install tensorflow scikit-learn matplotlib seaborn numpy
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks, regularizers

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
WINDOW_SIZE   = 64
N_CLASSES     = 5
BATCH_SIZE    = 32
EPOCHS        = 150
LR            = 1e-3
MODEL_DIR     = "models"
DATA_DIR      = "gesture_data"
SEED          = 42

GESTURE_NAMES = ["wave", "push", "hold", "move_up", "move_down"]

np.random.seed(SEED)
tf.random.set_seed(SEED)
os.makedirs(MODEL_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# Feature Engineering
# ─────────────────────────────────────────────

def extract_features(X: np.ndarray) -> np.ndarray:
    """
    Augment raw signal with hand-crafted Doppler-radar features.
    Input:  X  shape (N, WINDOW_SIZE)
    Output: X' shape (N, WINDOW_SIZE, 5)
    Channels:
        0 - raw normalized signal
        1 - first derivative  (velocity)
        2 - second derivative (acceleration)
        3 - rolling mean (window=8)
        4 - rolling std  (window=8)
    """
    N, T = X.shape
    out  = np.zeros((N, T, 5), dtype=np.float32)
    out[:, :, 0] = X

    # 1st & 2nd derivative
    out[:, 1:, 1]  = np.diff(X, axis=1)
    out[:, 2:, 2]  = np.diff(X, n=2, axis=1)

    # Rolling stats over window of 8
    w = 8
    for i in range(T):
        lo = max(0, i - w + 1)
        out[:, i, 3] = X[:, lo:i+1].mean(axis=1)
        out[:, i, 4] = X[:, lo:i+1].std(axis=1)

    # Normalize each channel to [-1, 1]
    for c in range(5):
        mx = np.abs(out[:, :, c]).max()
        if mx > 1e-8:
            out[:, :, c] /= mx

    return out


# ─────────────────────────────────────────────
# Model Definition: 1D CNN + GRU
# ─────────────────────────────────────────────

def build_model(input_shape=(WINDOW_SIZE, 5), n_classes=N_CLASSES):
    inp = keras.Input(shape=input_shape, name='signal_input')

    # ── Block 1: Local feature extraction ──
    x = layers.Conv1D(32, kernel_size=3, padding='same',
                      kernel_regularizer=regularizers.l2(1e-4))(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv1D(32, kernel_size=3, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.2)(x)

    # ── Block 2: Mid-range patterns ──
    x = layers.Conv1D(64, kernel_size=3, padding='same',
                      kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv1D(64, kernel_size=3, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.25)(x)

    # ── Block 3: High-level temporal abstraction ──
    x = layers.Conv1D(128, kernel_size=3, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.25)(x)

    # ── GRU: Sequential dependency ──
    x = layers.GRU(64, return_sequences=True, dropout=0.2, recurrent_dropout=0.1)(x)
    x = layers.GRU(32, return_sequences=False, dropout=0.2)(x)

    # ── Classifier head ──
    x = layers.Dense(64, activation='relu',
                     kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation='softmax', name='gesture_output')(x)

    model = keras.Model(inputs=inp, outputs=out, name='CNN_GRU_Gesture')
    return model


# ─────────────────────────────────────────────
# Load Data
# ─────────────────────────────────────────────

def load_data():
    import os
    import csv
    X, y = [], []
    for label_id in range(1, N_CLASSES + 1):  # 1 to 5
        label_name = GESTURE_NAMES[label_id - 1]  # since GESTURE_NAMES[0] = wave for label 1
        folder = os.path.join(DATA_DIR, label_name)
        if not os.path.exists(folder):
            continue
        for fname in os.listdir(folder):
            if not fname.endswith('.csv'):
                continue
            path = os.path.join(folder, fname)
            distances = []
            with open(path, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    distances.append(float(row['distance_cm']))
            if len(distances) == WINDOW_SIZE:
                X.append(distances)
                y.append(label_id)
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    print(f"[Data] Loaded X={X.shape}, y={y.shape}")
    return X, y


# ─────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────

def train():
    # ── Load & preprocess ──
    X_raw, y = load_data()
    # Remap labels 1->0, 2->1, ..., 5->4
    y = y - 1
    X = extract_features(X_raw)   # (N, 64, 5)
    print(f"[Features] X={X.shape}")

    # ── One-hot encode labels ──
    y_cat = keras.utils.to_categorical(y, N_CLASSES)

    # ── Split ──
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_cat, test_size=0.15, random_state=SEED, stratify=y
    )
    print(f"[Split]  Train={len(X_train)}  Val={len(X_val)}")

    # ── Class weights (handles imbalance) ──
    y_int = np.argmax(y_train, axis=1)
    cw    = compute_class_weight('balanced', classes=np.arange(N_CLASSES), y=y_int)
    class_weight_dict = dict(enumerate(cw))
    print("[CW]", {GESTURE_NAMES[k]: f"{v:.2f}" for k, v in class_weight_dict.items()})

    # ── Build model ──
    model = build_model(input_shape=(WINDOW_SIZE, 5))
    model.summary()

    # ── Optimizer with cosine decay ──
    total_steps = (len(X_train) // BATCH_SIZE) * EPOCHS
    lr_schedule = keras.optimizers.schedules.CosineDecayRestarts(
        initial_learning_rate=LR,
        first_decay_steps=total_steps // 5,
        t_mul=2.0,
        m_mul=0.9
    )
    optimizer = keras.optimizers.Adam(learning_rate=lr_schedule)

    model.compile(
        optimizer=optimizer,
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=['accuracy']
    )

    # ── Callbacks ──
    cb_list = [
        callbacks.EarlyStopping(
            monitor='val_accuracy', patience=25,
            restore_best_weights=True, verbose=1
        ),
        callbacks.ModelCheckpoint(
            filepath=os.path.join(MODEL_DIR, "best_model.keras"),
            monitor='val_accuracy', save_best_only=True, verbose=1
        ),
    ]

    # ── Train ──
    print("\n[Train] Starting…")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weight_dict,
        callbacks=cb_list,
        verbose=1
    )

    # ── Evaluate ──
    print("\n[Eval] Best model on validation set:")
    y_pred_prob = model.predict(X_val, verbose=0)
    y_pred = np.argmax(y_pred_prob, axis=1)
    y_true = np.argmax(y_val, axis=1)

    val_acc = np.mean(y_pred == y_true)
    print(f"  Validation Accuracy: {val_acc*100:.2f}%")
    print("\n" + classification_report(y_true, y_pred, target_names=GESTURE_NAMES))

    # ── Save ──
    model.save(os.path.join(MODEL_DIR, "gesture_model.keras"))
    print(f"\n[Saved] Model in {MODEL_DIR}/")

    # ── Plots ──
    _plot_history(history)
    _plot_confusion_matrix(y_true, y_pred)

    return model, history


# ─────────────────────────────────────────────
# Visualization
# ─────────────────────────────────────────────

def _plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history.history['accuracy'],    label='Train Acc',  color='steelblue')
    axes[0].plot(history.history['val_accuracy'], label='Val Acc',   color='orange')
    axes[0].axhline(0.80, ls='--', color='red', alpha=0.5, label='80% target')
    axes[0].set_title("Accuracy"); axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history['loss'],     label='Train Loss', color='steelblue')
    axes[1].plot(history.history['val_loss'], label='Val Loss',   color='orange')
    axes[1].set_title("Loss"); axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.suptitle("CNN+GRU Training History", fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "training_history.png"), dpi=150)
    plt.show()
    print(f"[Plot] Saved training_history.png")


def _plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=GESTURE_NAMES, yticklabels=GESTURE_NAMES)
    plt.title("Confusion Matrix")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "confusion_matrix.png"), dpi=150)
    plt.show()
    print(f"[Plot] Saved confusion_matrix.png")


# ─────────────────────────────────────────────
# Entry
# ─────────────────────────────────────────────
if __name__ == '__main__':
    train()
