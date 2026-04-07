"""
RD-03E Gesture Model → TFLite INT8 Quantization
Part 4: Convert Keras model to TFLite + INT8 + C array for STM32

Usage:
    python part4_tflite_convert.py

Output:
    models/gesture_model.tflite          (float32)
    models/gesture_model_int8.tflite     (INT8 quantized)
    models/gesture_model_int8.h          (C header for embedding)
    models/model_info.txt                (size + layer report)
"""

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
MODEL_DIR   = "models"
AUG_DIR     = "gesture_data_augmented"
WINDOW_SIZE = 64
N_FEATURES  = 5
N_CLASSES   = 5
GESTURE_NAMES = ["wave", "push", "hold", "move_up", "move_down"]

# STM32F446RE constraints
FLASH_KB = 512
RAM_KB   = 128
# Reserve ~64KB RAM for OS + stack + buffers
RAM_FOR_MODEL_KB = 64


# ─────────────────────────────────────────────
# Feature extraction (must mirror Part 3 exactly)
# ─────────────────────────────────────────────

def extract_features(X: np.ndarray) -> np.ndarray:
    N, T = X.shape
    out  = np.zeros((N, T, N_FEATURES), dtype=np.float32)
    out[:, :, 0] = X
    out[:, 1:, 1] = np.diff(X, axis=1)
    out[:, 2:, 2] = np.diff(X, n=2, axis=1)
    w = 8
    for i in range(T):
        lo = max(0, i - w + 1)
        out[:, i, 3] = X[:, lo:i+1].mean(axis=1)
        out[:, i, 4] = X[:, lo:i+1].std(axis=1)
    for c in range(N_FEATURES):
        mx = np.abs(out[:, :, c]).max()
        if mx > 1e-8:
            out[:, :, c] /= mx
    return out


# ─────────────────────────────────────────────
# Representative dataset for INT8 calibration
# ─────────────────────────────────────────────

def get_representative_dataset():
    xp = os.path.join(AUG_DIR, "X_augmented.npy")
    if os.path.exists(xp):
        X_raw = np.load(xp)
    else:
        # synthetic fallback
        print("[WARN] No augmented data found — using synthetic calibration data")
        X_raw = np.random.rand(200, WINDOW_SIZE).astype(np.float32)

    X = extract_features(X_raw)
    # Use up to 200 representative samples
    n = min(200, len(X))
    idx = np.random.choice(len(X), n, replace=False)
    samples = X[idx].astype(np.float32)

    def generator():
        for s in samples:
            yield [s[np.newaxis, :, :]]   # shape (1, 64, 5)

    return generator


# ─────────────────────────────────────────────
# Convert: Keras → TFLite Float32
# ─────────────────────────────────────────────

def convert_float32(model_path: str, output_path: str):
    model = keras.models.load_model(model_path)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    # Support SELECT_TF_OPS for GRU layers
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS
    ]
    converter._experimental_lower_tensor_list_ops = False
    tflite_model = converter.convert()
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    size_kb = len(tflite_model) / 1024
    print(f"[Float32] Size: {size_kb:.1f} KB  →  {output_path}")
    return tflite_model


# ─────────────────────────────────────────────
# Convert: Keras → TFLite INT8
# ─────────────────────────────────────────────

def convert_int8(model_path: str, output_path: str):
    model = keras.models.load_model(model_path)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    # Full integer quantization with SELECT_TF_OPS for GRU
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = get_representative_dataset()
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
        tf.lite.OpsSet.SELECT_TF_OPS
    ]
    converter._experimental_lower_tensor_list_ops = False
    converter.inference_input_type  = tf.int8
    converter.inference_output_type = tf.int8

    tflite_int8 = converter.convert()
    with open(output_path, 'wb') as f:
        f.write(tflite_int8)
    size_kb = len(tflite_int8) / 1024
    print(f"[INT8]    Size: {size_kb:.1f} KB  →  {output_path}")
    return tflite_int8


# ─────────────────────────────────────────────
# Export: .tflite → C header array
# ─────────────────────────────────────────────

def tflite_to_c_header(tflite_bytes: bytes, output_path: str,
                        array_name: str = "gesture_model_data"):
    lines = [
        "/* Auto-generated TFLite model for STM32 */",
        "/* Do not edit manually */",
        "#ifndef GESTURE_MODEL_H",
        "#define GESTURE_MODEL_H",
        "",
        "#include <stdint.h>",
        "",
        f"#define GESTURE_MODEL_SIZE {len(tflite_bytes)}",
        "",
        f"const uint8_t {array_name}[] = {{",
    ]

    # Format as hex array, 16 bytes per line
    chunks = [tflite_bytes[i:i+16] for i in range(0, len(tflite_bytes), 16)]
    for chunk in chunks:
        hex_str = ", ".join(f"0x{b:02x}" for b in chunk)
        lines.append(f"  {hex_str},")

    lines += ["};", "", "#endif  /* GESTURE_MODEL_H */", ""]

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))

    print(f"[C Header] Exported {len(tflite_bytes)} bytes → {output_path}")


# ─────────────────────────────────────────────
# Benchmark: Run inference on INT8 model
# ─────────────────────────────────────────────

def benchmark_inference(tflite_path: str, n_runs: int = 100):
    import time

    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()

    inp_details = interpreter.get_input_details()
    out_details = interpreter.get_output_details()

    inp_shape = inp_details[0]['shape']    # e.g. (1, 64, 5)
    inp_dtype = inp_details[0]['dtype']

    print(f"\n[Benchmark] Input shape: {inp_shape}  dtype: {inp_dtype}")

    # Build dummy input
    if inp_dtype == np.int8:
        dummy = np.random.randint(-128, 127, size=inp_shape, dtype=np.int8)
    else:
        dummy = np.random.rand(*inp_shape).astype(np.float32)

    # Warm up
    for _ in range(5):
        interpreter.set_tensor(inp_details[0]['index'], dummy)
        interpreter.invoke()

    # Time it
    start = time.perf_counter()
    for _ in range(n_runs):
        interpreter.set_tensor(inp_details[0]['index'], dummy)
        interpreter.invoke()
    elapsed = (time.perf_counter() - start) / n_runs * 1000  # ms

    out = interpreter.get_tensor(out_details[0]['index'])
    print(f"[Benchmark] Avg inference (host CPU): {elapsed:.2f} ms per sample")
    print(f"[Benchmark] Output: {out}")
    print("[NOTE] On STM32F446RE Cortex-M4 @ 180MHz, expect ~5–50ms depending on model size.")
    return elapsed


# ─────────────────────────────────────────────
# Memory estimate for STM32
# ─────────────────────────────────────────────

def check_stm32_constraints(tflite_int8_path: str):
    with open(tflite_int8_path, 'rb') as f:
        size_bytes = len(f.read())
    size_kb = size_bytes / 1024

    # TFLite Micro needs arena for activations (~2-3x model size heuristic)
    arena_kb = size_kb * 2.5

    print("\n── STM32F446RE Constraint Check ─────────────────")
    print(f"  Model Flash:       {size_kb:.1f} KB  / {FLASH_KB} KB Flash  {'✓' if size_kb < FLASH_KB*0.6 else '✗ TOO LARGE'}")
    print(f"  Arena RAM (est):   {arena_kb:.1f} KB  / {RAM_FOR_MODEL_KB} KB available RAM  {'✓' if arena_kb < RAM_FOR_MODEL_KB else '✗ REDUCE MODEL'}")
    print(f"  Input buffer:      {WINDOW_SIZE * N_FEATURES * 1:.0f} B  (INT8 × {WINDOW_SIZE}×{N_FEATURES})")
    print("─────────────────────────────────────────────────")

    if size_kb > FLASH_KB * 0.5:
        print("[WARN] Model is large. Consider reducing GRU units (64→32) or CNN filters.")
    if arena_kb > RAM_FOR_MODEL_KB:
        print("[WARN] Arena may exceed RAM. Use CMSIS-NN optimized kernels or reduce model.")


# ─────────────────────────────────────────────
# Write model_info.txt
# ─────────────────────────────────────────────

def write_model_info(float_path, int8_path):
    lines = []
    for label, path in [("Float32", float_path), ("INT8", int8_path)]:
        with open(path, 'rb') as f:
            data = f.read()
        lines.append(f"{label}: {len(data)} bytes  ({len(data)/1024:.1f} KB)")

    interpreter = tf.lite.Interpreter(model_path=int8_path)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()
    out = interpreter.get_output_details()
    lines.append(f"\nINT8 Input:  {inp[0]['shape']}  dtype={inp[0]['dtype'].__name__}")
    lines.append(f"INT8 Output: {out[0]['shape']}  dtype={out[0]['dtype'].__name__}")
    lines.append(f"\nInput scale:     {inp[0]['quantization']}")
    lines.append(f"Output scale:    {out[0]['quantization']}")
    lines.append("\nGesture label mapping:")
    for i, name in enumerate(GESTURE_NAMES):
        lines.append(f"  {i} = {name}")

    info_path = os.path.join(MODEL_DIR, "model_info.txt")
    with open(info_path, 'w') as f:
        f.write('\n'.join(lines))
    print(f"\n[Info] Written to {info_path}")
    for l in lines:
        print(" ", l)


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  RD-03E Model → TFLite INT8 Conversion")
    print("=" * 55)

    # Try to find the saved model
    keras_path = os.path.join(MODEL_DIR, "gesture_model.keras")

    if os.path.exists(keras_path):
        model_source = keras_path
    else:
        print("[ERROR] No trained model found (gesture_model.keras). Run part3_train_model.py first.")
        sys.exit(1)

    float_out = os.path.join(MODEL_DIR, "gesture_model.tflite")
    int8_out  = os.path.join(MODEL_DIR, "gesture_model_int8.tflite")
    c_header  = os.path.join(MODEL_DIR, "gesture_model_int8.h")

    print(f"\n[Source] {model_source}")

    # Convert
    convert_float32(model_source, float_out)
    int8_bytes = convert_int8(model_source, int8_out)

    # Export C header
    tflite_to_c_header(int8_bytes, c_header)

    # Benchmark on host
    benchmark_inference(int8_out)

    # Check STM32 constraints
    check_stm32_constraints(int8_out)

    # Summary
    write_model_info(float_out, int8_out)

    print(f"\n[Done] All outputs in {MODEL_DIR}/")
    print("  Copy gesture_model_int8.h (or gesture_model_int8.tflite via SD) to STM32 project")


if __name__ == '__main__':
    main()
