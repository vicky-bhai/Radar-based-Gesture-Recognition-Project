"""
RD-03E Real-Time Prediction Pipeline
Part 6: Sliding window inference, buffer management, false-positive reduction

This script runs on your PC to validate the pipeline before deploying to STM32.
It reads live radar data, runs the TFLite model, and displays predictions.

Usage:
    python part6_realtime_predict.py --port COM3 --baud 256000 --stm32-port COM10

Requirements:
    pip install pyserial tflite-runtime matplotlib numpy scipy
    (or use full TensorFlow: tensorflow replaces tflite-runtime)
"""

import serial
import time
import argparse
import threading
import queue
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from collections import deque
from scipy.signal import butter, filtfilt

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
WINDOW_SIZE          = 64
N_FEATURES           = 5
N_CLASSES            = 5
OVERLAP_RATIO        = 0.5       # 50% sliding window overlap
CONFIDENCE_THRESHOLD = 0.20      # Reference threshold for UI
MIN_GESTURE_GAP_S    = 1.5       # Seconds between valid gesture outputs
SMOOTH_VOTES         = 3         # Majority vote over last N predictions

MODEL_PATH   = "models/gesture_model_int8.tflite"
FALLBACK_KERAS = "models/gesture_model.keras"

STM32_PORT   = "COM10"  # Serial port for STM32 LED control
STM32_BAUD   = 115200   # Baud rate for STM32

GESTURE_NAMES = ["wave", "push", "hold", "move_up", "move_down"]
GESTURE_COMMANDS = ['W', 'P', 'H', 'U', 'D']  # Commands to send to STM32
GESTURE_COLORS = {
    0: '#2ecc71',   # wave       — green
    1: '#e74c3c',   # push       — red
    2: '#3498db',   # hold       — blue
    3: '#f39c12',   # move_up    — orange
    4: '#9b59b6',   # move_down  — purple
}


# ─────────────────────────────────────────────
# Load model (TFLite preferred, fallback to Keras)
# ─────────────────────────────────────────────
def load_model():
    import os
    if os.path.exists(MODEL_PATH):
        try:
            import tflite_runtime.interpreter as tflite
            interp = tflite.Interpreter(model_path=MODEL_PATH)
        except ImportError:
            import tensorflow as tf
            interp = tf.lite.Interpreter(model_path=MODEL_PATH)
        interp.allocate_tensors()
        inp = interp.get_input_details()
        out = interp.get_output_details()
        print(f"[Model] TFLite INT8 loaded: {MODEL_PATH}")
        print(f"  Input:  {inp[0]['shape']}  dtype={inp[0]['dtype'].__name__}")
        print(f"  Output: {out[0]['shape']}  dtype={out[0]['dtype'].__name__}")
        return ('tflite', interp, inp, out)

    if os.path.exists(FALLBACK_KERAS):
        import tensorflow as tf
        model = tf.keras.models.load_model(FALLBACK_KERAS)
        print(f"[Model] Keras loaded (fallback): {FALLBACK_KERAS}")
        return ('keras', model, None, None)

    raise FileNotFoundError(
        "No model found. Run part3_train_model.py then part4_tflite_convert.py first."
    )


# ─────────────────────────────────────────────
# Feature extraction (mirrors Part 3 / Part 5 exactly)
# ─────────────────────────────────────────────
def extract_features_single(window_raw: np.ndarray) -> np.ndarray:
    """
    Input:  (WINDOW_SIZE,) float array, raw distance in cm
    Output: (WINDOW_SIZE, N_FEATURES) float32
    """
    T = len(window_raw)
    out = np.zeros((T, N_FEATURES), dtype=np.float32)

    # Butterworth low-pass (fc=3Hz, fs=20Hz)
    b, a = butter(2, 3 / 10.0, btype='low')
    filt = filtfilt(b, a, window_raw)
    # Normalize to [0,1]
    mn, mx = filt.min(), filt.max()
    if mx - mn > 1e-6:
        filt = (filt - mn) / (mx - mn)

    out[:, 0] = filt
    out[1:, 1] = np.diff(filt)
    out[2:, 2] = np.diff(filt, n=2)

    w = 8
    for i in range(T):
        lo = max(0, i - w + 1)
        seg = filt[lo:i+1]
        out[i, 3] = seg.mean()
        out[i, 4] = seg.std()

    # Per-channel normalization to [-1,1]
    for c in range(N_FEATURES):
        mx_c = np.abs(out[:, c]).max()
        if mx_c > 1e-8:
            out[:, c] /= mx_c

    return out


# ─────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────
def run_inference_tflite(interp, inp_det, out_det, features: np.ndarray):
    """features: (WINDOW_SIZE, N_FEATURES)"""
    inp_dtype = inp_det[0]['dtype']
    inp_data  = features[np.newaxis, :, :].astype(np.float32)   # (1, 64, 5)

    if inp_dtype == np.int8:
        scale    = inp_det[0]['quantization_parameters']['scales'][0]
        zp       = inp_det[0]['quantization_parameters']['zero_points'][0]
        if scale < 1e-10:
            scale = inp_det[0]['quantization'][0]
            zp    = inp_det[0]['quantization'][1]
        inp_data = np.clip(np.round(inp_data / scale) + zp, -128, 127).astype(np.int8)

    interp.set_tensor(inp_det[0]['index'], inp_data)
    interp.invoke()
    out = interp.get_tensor(out_det[0]['index'])

    if out.dtype == np.int8:
        scale = out_det[0]['quantization_parameters']['scales'][0]
        zp    = out_det[0]['quantization_parameters']['zero_points'][0]
        if scale < 1e-10:
            scale = out_det[0]['quantization'][0]
            zp    = out_det[0]['quantization'][1]
        out = (out.astype(np.float32) - zp) * scale

    return out.flatten()   # (N_CLASSES,) probabilities


def run_inference_keras(model, features: np.ndarray):
    inp = features[np.newaxis, :, :].astype(np.float32)
    out = model.predict(inp, verbose=0)
    return out.flatten()


# ─────────────────────────────────────────────
# Sliding Window Manager
# ─────────────────────────────────────────────
class SlidingWindowPredictor:
    def __init__(self, model_tuple):
        self.model_type, self.model_obj, self.inp_det, self.out_det = model_tuple
        self.step = max(1, int(WINDOW_SIZE * (1 - OVERLAP_RATIO)))
        self.buffer = deque(maxlen=WINDOW_SIZE * 2)
        self.sample_since_last_infer = 0
        self.vote_queue = deque(maxlen=SMOOTH_VOTES)
        self.last_trigger_time = 0.0

        self.prediction_history = []   # (time, gesture_id, confidence)
        self._lock = threading.Lock()

    def push_sample(self, dist_cm: float) -> dict | None:
        """
        Push one new radar sample. Returns prediction dict or None.
        """
        with self._lock:
            self.buffer.append(dist_cm)
            self.sample_since_last_infer += 1

            if len(self.buffer) < WINDOW_SIZE:
                return None

            if self.sample_since_last_infer < self.step:
                return None

            self.sample_since_last_infer = 0

        # Grab window (outside lock to avoid blocking UART thread)
        window = np.array(list(self.buffer)[-WINDOW_SIZE:], dtype=np.float32)

        # Features
        features = extract_features_single(window)

        # Inference
        if self.model_type == 'tflite':
            probs = run_inference_tflite(
                self.model_obj, self.inp_det, self.out_det, features)
        else:
            probs = run_inference_keras(self.model_obj, features)

        predicted = int(np.argmax(probs))
        confidence = float(probs[predicted])

        # Per-class confidence thresholds
        thresholds = {
            0: 0.40,  # wave
            1: 0.80,  # push
            2: 0.80,  # hold
            3: 0.40,  # move_up
            4: 0.40,  # move_down
        }

        # Check if the voted class meets its threshold
        # Majority vote smoothing
        self.vote_queue.append(predicted)
        from collections import Counter
        vote_result = Counter(self.vote_queue).most_common(1)[0][0]

        # Priority logic: prefer wave/move_up/move_down at low thresholds, else push/hold at 80%
        low_priority = [0, 3, 4]  # wave, move_up, move_down
        low_thresholds = [0.05, 0.20, 0.20]  # wave 5%, move_up/down 20%
        high_priority = [1, 2]    # push, hold
        high_threshold = 0.80

        # Check if voted class meets its threshold
        if vote_result in low_priority:
            idx = low_priority.index(vote_result)
            if probs[vote_result] >= low_thresholds[idx]:
                final_class = vote_result
                confidence = probs[vote_result]
            else:
                final_class = None
        elif vote_result in high_priority and probs[vote_result] >= high_threshold:
            final_class = vote_result
            confidence = probs[vote_result]
        else:
            final_class = None

        if final_class is None:
            # Override with priority: check low priority first
            candidates = [(i, probs[i], low_thresholds[low_priority.index(i)]) for i in low_priority]
            valid_low = [(i, p) for i, p, t in candidates if p >= t]
            if valid_low:
                final_class, confidence = max(valid_low, key=lambda x: x[1])
            else:
                # Check high priority
                valid_high = [(i, probs[i]) for i in high_priority if probs[i] >= high_threshold]
                if valid_high:
                    final_class, confidence = max(valid_high, key=lambda x: x[1])

        result = {
            'raw_class':   predicted,
            'voted_class': final_class if final_class is not None else vote_result,
            'confidence':  confidence if final_class is not None else 0.0,
            'probs':       probs,
            'timestamp':   time.time(),
        }

        result = {
            'raw_class':   predicted,
            'voted_class': final_class if final_class is not None else vote_result,
            'confidence':  confidence,
            'probs':       probs,
            'timestamp':   time.time(),
        }

        # Apply time debounce
        now = time.time()
        if (final_class is not None and
                (now - self.last_trigger_time) >= MIN_GESTURE_GAP_S):
            self.last_trigger_time = now
            result['triggered'] = True
            self.prediction_history.append((now, final_class, confidence))
            return result

        result['triggered'] = False
        return result


# ─────────────────────────────────────────────
# RD-03E Serial Reader (same as Part 1)
# ─────────────────────────────────────────────
class RD03EParser:
    HEADER, FOOTER, FRAME_LEN = 0xAA, 0x55, 5
    def __init__(self): self._buf = bytearray()
    def feed(self, data):
        self._buf.extend(data)
        results = []
        while len(self._buf) >= self.FRAME_LEN:
            idx = self._buf.find(self.HEADER)
            if idx == -1: self._buf.clear(); break
            if idx > 0: del self._buf[:idx]
            if len(self._buf) < self.FRAME_LEN: break
            if self._buf[4] != self.FOOTER: del self._buf[0]; continue
            dist = (self._buf[2] << 8) | self._buf[1]
            results.append((dist, self._buf[3]))
            del self._buf[:self.FRAME_LEN]
        return results


class SerialReaderThread(threading.Thread):
    def __init__(self, port, baud, data_q):
        super().__init__(daemon=True)
        self.port = port; self.baud = baud; self.data_q = data_q
        self._stop = threading.Event()
        self.parser = RD03EParser()
    def run(self):
        try:
            ser = serial.Serial(self.port, self.baud, timeout=0.1)
            print(f"[Serial] {self.port} @ {self.baud}")
            while not self._stop.is_set():
                raw = ser.read(64)
                if raw:
                    for frame in self.parser.feed(raw):
                        self.data_q.put(frame)
            ser.close()
        except Exception as e:
            print(f"[Serial WARN] {e} — using synthetic data")
            self._run_synthetic()
    def _run_synthetic(self):
        t = 0.0
        while not self._stop.is_set():
            dist = int(80 + 30*np.sin(2*np.pi*0.3*t) + np.random.randn()*4)
            dist = max(30, min(220, dist))
            self.data_q.put((dist, 0))
            t += 1/20; time.sleep(1/20)
    def stop(self): self._stop.set()


# ─────────────────────────────────────────────
# Live Dashboard
# ─────────────────────────────────────────────
class RealtimeDashboard:
    def __init__(self, predictor: SlidingWindowPredictor, data_q: queue.Queue):
        self.predictor = predictor
        self.data_q    = data_q
        self.dist_buf  = deque(maxlen=200)
        self.conf_buf  = deque(maxlen=200)
        self.last_result = None
        # STM32 serial for LED control
        try:
            self.stm32_serial = serial.Serial(STM32_PORT, STM32_BAUD, timeout=0.1)
            print(f"[STM32] Connected to {STM32_PORT} @ {STM32_BAUD}")
        except serial.SerialException as e:
            print(f"[STM32] Error connecting to {STM32_PORT}: {e}")
            self.stm32_serial = None

    def _drain(self):
        while not self.data_q.empty():
            dist, _ = self.data_q.get_nowait()
            self.dist_buf.append(dist)
            result = self.predictor.push_sample(dist)
            if result is not None:
                self.conf_buf.append(result['confidence'])
                self.last_result = result
                # Send command to STM32 if triggered
                if result['triggered'] and self.stm32_serial:
                    cmd = GESTURE_COMMANDS[result['voted_class']]
                    try:
                        self.stm32_serial.write(cmd.encode())
                        print(f"[STM32] Sent command: {cmd} ({GESTURE_NAMES[result['voted_class']]})")
                    except serial.SerialException as e:
                        print(f"[STM32] Send error: {e}")
            else:
                self.conf_buf.append(0.0)

    def run(self):
        fig = plt.figure(figsize=(14, 8))
        fig.patch.set_facecolor('#1a1a2e')

        ax_dist = fig.add_subplot(3, 1, 1)
        ax_conf = fig.add_subplot(3, 1, 2)
        ax_bar  = fig.add_subplot(3, 1, 3)

        for ax in [ax_dist, ax_conf]:
            ax.set_facecolor('#16213e')
            ax.tick_params(colors='white')
            ax.spines['bottom'].set_color('#444')
            ax.spines['left'].set_color('#444')

        ax_bar.set_facecolor('#16213e')

        line_dist, = ax_dist.plot([], [], color='#00b4d8', lw=1.5)
        line_conf, = ax_conf.plot([], [], color='#f72585', lw=1.5)
        conf_thresh = ax_conf.axhline(CONFIDENCE_THRESHOLD, color='yellow',
                                       ls='--', alpha=0.6, label=f'Threshold {CONFIDENCE_THRESHOLD}')
        ax_dist.set_ylim(0, 250); ax_dist.set_xlim(0, 200)
        ax_conf.set_ylim(0, 1.0); ax_conf.set_xlim(0, 200)
        ax_dist.set_ylabel("Distance (cm)", color='white')
        ax_conf.set_ylabel("Confidence", color='white')
        ax_conf.legend(facecolor='#16213e', labelcolor='white', fontsize=8)

        ax_bar.set_xlim(0, 1)
        ax_bar.set_yticks(range(N_CLASSES))
        ax_bar.set_yticklabels(GESTURE_NAMES, color='white')

        gesture_text = fig.text(0.5, 0.96, 'Waiting for gesture…',
                                 ha='center', va='top', fontsize=18,
                                 color='white', fontweight='bold')

        def update(frame):
            self._drain()

            d = np.array(list(self.dist_buf))
            c = np.array(list(self.conf_buf))
            line_dist.set_data(np.arange(len(d)), d)
            line_conf.set_data(np.arange(len(c)), c)

            # Update bar chart with latest probabilities
            ax_bar.cla()
            ax_bar.set_facecolor('#16213e')
            if self.last_result is not None:
                probs = self.last_result['probs']
                voted = self.last_result['voted_class']
                colors = [GESTURE_COLORS.get(i, '#888') for i in range(N_CLASSES)]
                bars = ax_bar.barh(range(N_CLASSES), probs, color=colors, alpha=0.75)
                ax_bar.set_xlim(0, 1.05)
                ax_bar.set_yticks(range(N_CLASSES))
                ax_bar.set_yticklabels(GESTURE_NAMES, color='white')
                ax_bar.tick_params(colors='white')
                ax_bar.axvline(0.20, color='yellow', ls='--', alpha=0.6)

                if self.last_result['triggered']:
                    gname = GESTURE_NAMES[voted]
                    conf  = self.last_result['confidence']
                    color = GESTURE_COLORS.get(voted, 'white')
                    gesture_text.set_text(f'▶  {gname.upper()}  ({conf*100:.0f}%)')
                    gesture_text.set_color(color)
                else:
                    probs = self.last_result['probs']
                    if probs[0] < 0.30 and probs[3] < 0.30 and probs[4] < 0.30:
                        gesture_text.set_text('Unsure')
                        gesture_text.set_color('#ff6b6b')  # Red for unsure
                    else:
                        gesture_text.set_text('Listening…')
                        gesture_text.set_color('#aaaaaa')

            return line_dist, line_conf, gesture_text

        ani = animation.FuncAnimation(fig, update, interval=80, blit=False)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.show()


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', default='COM3', help='RD-03E serial port')
    parser.add_argument('--baud', default=256000, type=int, help='RD-03E baud rate')
    parser.add_argument('--stm32-port', default='COM10', help='STM32 serial port for LED control')
    parser.add_argument('--stm32-baud', default=115200, type=int, help='STM32 baud rate')
    args = parser.parse_args()

    # Update global config
    global STM32_PORT, STM32_BAUD
    STM32_PORT = args.stm32_port
    STM32_BAUD = args.stm32_baud

    print("=" * 55)
    print("  RD-03E Real-Time Prediction Pipeline")
    print("=" * 55)

    model_tuple = load_model()
    predictor   = SlidingWindowPredictor(model_tuple)
    data_q      = queue.Queue()

    reader = SerialReaderThread(args.port, args.baud, data_q)
    reader.start()

    dash = RealtimeDashboard(predictor, data_q)
    try:
        dash.run()
    finally:
        reader.stop()
        print("\n[Done] Prediction pipeline stopped.")
        if predictor.prediction_history:
            print(f"\nSession summary: {len(predictor.prediction_history)} gestures detected")
            from collections import Counter
            names = [GESTURE_NAMES[g] for _, g, _ in predictor.prediction_history]
            for name, cnt in Counter(names).most_common():
                print(f"  {name}: {cnt}")


if __name__ == '__main__':
    main()
