"""
RD-03E Gesture Data Recorder
Part 1: Real-time serial reading, labeling, live plotting, CSV saving

Requirements:
    pip install pyserial matplotlib numpy scipy keyboard

Usage:
    python part1_data_recorder.py --port COM9 --baud 256000

Keys during recording session:
    1 = Wave
    2 = Push
    3 = Hold
    4 = Move Up
    5 = Move Down
    q = Quit
    s = Save current buffer as sample
"""

import serial
import struct
import time
import csv
import os
import argparse
import threading
import queue
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from collections import deque
from scipy.signal import butter, filtfilt
from datetime import datetime
import keyboard

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
WINDOW_SIZE       = 64          # timesteps per sample
SAMPLING_RATE_HZ  = 20          # RD-03E reports at ~20 Hz (50ms cycle)
PLOT_BUFFER_LEN   = 200         # points shown on live plot
DATA_DIR          = "gesture_data"
GESTURE_LABELS    = {
    1: "wave",
    2: "push",
    3: "hold",
    4: "move_up",
    5: "move_down",
}

# ─────────────────────────────────────────────
# RD-03E Frame Parser
# Protocol: AA + dist_low + dist_high + gesture + 55
# ─────────────────────────────────────────────
class RD03EParser:
    HEADER = 0xAA
    FOOTER = 0x55
    FRAME_LEN = 5

    def __init__(self):
        self._buf = bytearray()

    def feed(self, data: bytes):
        """Feed raw bytes; returns list of (distance_cm, gesture_byte) tuples."""
        self._buf.extend(data)
        results = []
        while len(self._buf) >= self.FRAME_LEN:
            # Find header
            idx = self._buf.find(self.HEADER)
            if idx == -1:
                self._buf.clear()
                break
            if idx > 0:
                del self._buf[:idx]
            if len(self._buf) < self.FRAME_LEN:
                break
            # Check footer
            if self._buf[4] != self.FOOTER:
                del self._buf[0]  # resync
                continue
            dist_low  = self._buf[1]
            dist_high = self._buf[2]
            gesture   = self._buf[3]
            distance  = (dist_high << 8) | dist_low  # little-endian
            results.append((distance, gesture))
            del self._buf[:self.FRAME_LEN]
        return results


# ─────────────────────────────────────────────
# Butterworth Low-pass filter
# ─────────────────────────────────────────────
def butter_lowpass(cutoff=3.0, fs=20.0, order=3):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return b, a

def apply_lowpass(data, cutoff=3.0, fs=20.0, order=3):
    if len(data) < 10:
        return data
    b, a = butter_lowpass(cutoff, fs, order)
    return filtfilt(b, a, data)

def moving_average(data, window=5):
    if len(data) < window:
        return data
    return np.convolve(data, np.ones(window)/window, mode='same')


# ─────────────────────────────────────────────
# CSV Writer
# ─────────────────────────────────────────────
def ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)
    for lbl in GESTURE_LABELS.values():
        os.makedirs(os.path.join(DATA_DIR, lbl), exist_ok=True)

def save_sample(window: np.ndarray, label_id: int, sample_idx: int):
    """Save one window (WINDOW_SIZE,) to CSV."""
    label_name = GESTURE_LABELS[label_id]
    fname = os.path.join(DATA_DIR, label_name,
                         f"{label_name}_{sample_idx:04d}.csv")
    with open(fname, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["timestep", "distance_cm", "label_id", "label_name"])
        for i, val in enumerate(window):
            writer.writerow([i, float(val), label_id, label_name])
    return fname

def load_all_samples():
    """Load all saved CSV samples → X (N, WINDOW_SIZE), y (N,)"""
    X, y = [], []
    for label_id, label_name in GESTURE_LABELS.items():
        folder = os.path.join(DATA_DIR, label_name)
        if not os.path.exists(folder):
            continue
        for fname in os.listdir(folder):
            if not fname.endswith('.csv'):
                continue
            path = os.path.join(folder, fname)
            vals = []
            with open(path, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    vals.append(float(row['distance_cm']))
            if len(vals) == WINDOW_SIZE:
                X.append(vals)
                y.append(label_id)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


# ─────────────────────────────────────────────
# Serial Reader Thread
# ─────────────────────────────────────────────
class SerialReader(threading.Thread):
    def __init__(self, port, baud, data_queue):
        super().__init__(daemon=True)
        self.port = port
        self.baud = baud
        self.data_queue = data_queue
        self._stop_event = threading.Event()
        self.parser = RD03EParser()

    def run(self):
        try:
            ser = serial.Serial(self.port, self.baud, timeout=0.1)
            print(f"[Serial] Connected: {self.port} @ {self.baud}")
            while not self._stop_event.is_set():
                raw = ser.read(64)
                if raw:
                    frames = self.parser.feed(raw)
                    for frame in frames:
                        self.data_queue.put(frame)
            ser.close()
        except serial.SerialException as e:
            print(f"[Serial ERROR] {e}")
            # Fall back to synthetic data for testing without hardware
            print("[Serial] Falling back to SYNTHETIC data (for testing)")
            self._run_synthetic()

    def _run_synthetic(self):
        """Generate fake radar data so the UI can be tested without hardware."""
        t = 0.0
        while not self._stop_event.is_set():
            dist = int(80 + 30 * np.sin(2 * np.pi * 0.3 * t) + np.random.randn() * 3)
            dist = max(30, min(220, dist))
            gesture = 0
            self.data_queue.put((dist, gesture))
            t += 1.0 / SAMPLING_RATE_HZ
            time.sleep(1.0 / SAMPLING_RATE_HZ)

    def stop(self):
        self._stop_event.set()


# ─────────────────────────────────────────────
# Keyboard Listener Thread
# ─────────────────────────────────────────────
class KeyboardListener(threading.Thread):
    def __init__(self, cmd_queue):
        super().__init__(daemon=True)
        self.cmd_queue = cmd_queue

    def run(self):
        def on_press(event):
            key = event.name.lower()
            if key in ['1','2','3','4','5','s','r','q','enter']:
                if key == 'enter':
                    key = ''
                self.cmd_queue.put(key)
                if key == 'q':
                    keyboard.unhook_all()
        keyboard.on_press(on_press)
        # Keep the thread alive
        while True:
            time.sleep(0.1)


# ─────────────────────────────────────────────
# Main Recorder App
# ─────────────────────────────────────────────
class GestureRecorder:
    def __init__(self, port, baud):
        ensure_data_dir()
        self.data_queue   = queue.Queue()
        self.cmd_queue    = queue.Queue()
        self.raw_buf      = deque(maxlen=PLOT_BUFFER_LEN)
        self.filt_buf     = deque(maxlen=PLOT_BUFFER_LEN)
        self.record_buf   = deque(maxlen=WINDOW_SIZE * 4)  # rolling capture buffer
        self.current_label = 1
        self.sample_counts = {k: 0 for k in GESTURE_LABELS}
        self.recording    = False
        self.record_start = 0

        # Count existing samples on disk
        for label_id, label_name in GESTURE_LABELS.items():
            folder = os.path.join(DATA_DIR, label_name)
            if os.path.exists(folder):
                count = len([f for f in os.listdir(folder) if f.endswith('.csv')])
                self.sample_counts[label_id] = count

        # Start threads
        self.serial_reader = SerialReader(port, baud, self.data_queue)
        self.serial_reader.start()
        self.kb_listener   = KeyboardListener(self.cmd_queue)
        self.kb_listener.start()

    def _drain_queue(self):
        """Pull all pending data into buffers."""
        while not self.data_queue.empty():
            dist, _ = self.data_queue.get_nowait()
            self.raw_buf.append(dist)
            self.record_buf.append(dist)

    def _process_commands(self):
        while not self.cmd_queue.empty():
            cmd = self.cmd_queue.get_nowait()
            if cmd in [str(i) for i in GESTURE_LABELS]:
                self.current_label = int(cmd)
                print(f"\n[Label] → {GESTURE_LABELS[self.current_label]}")
            elif cmd == 's' or cmd == '':
                self._save_current_window()
            elif cmd == 'r':
                self.recording = not self.recording
                state = "STARTED" if self.recording else "STOPPED"
                print(f"\n[Record] {state}")
            elif cmd == 'q':
                return False
        return True

    def _save_current_window(self):
        if len(self.record_buf) < WINDOW_SIZE:
            print(f"\n[WARN] Not enough data ({len(self.record_buf)}/{WINDOW_SIZE}). Keep moving!")
            return
        # Take the most recent WINDOW_SIZE samples
        window_raw = np.array(list(self.record_buf)[-WINDOW_SIZE:], dtype=np.float32)
        # Filter
        window_filt = apply_lowpass(window_raw)
        # Check for significant variation (>40cm) except for no_gesture
        mn, mx = window_filt.min(), window_filt.max()
        if self.current_label != 0 and mx - mn <= 40:
            print(f"\n[WARN] Insufficient variation ({mx - mn:.1f}cm <= 40cm). No gesture detected.")
            return
        # Normalize to [0, 1]
        if mx - mn > 1e-6:
            window_norm = (window_filt - mn) / (mx - mn)
        else:
            window_norm = window_filt - mn
        # Save
        idx = self.sample_counts[self.current_label]
        fname = save_sample(window_norm, self.current_label, idx)
        self.sample_counts[self.current_label] += 1
        print(f"\n[SAVED] {fname}  |  Total {GESTURE_LABELS[self.current_label]}: {self.sample_counts[self.current_label]}")
        self._print_progress()

    def _print_progress(self):
        print("\n── Sample Counts ──────────────────")
        for lid, lname in GESTURE_LABELS.items():
            bar = '█' * min(self.sample_counts[lid], 40)
            print(f"  {lid}:{lname:<12} {bar} {self.sample_counts[lid]}")
        print("───────────────────────────────────")

    def run(self):
        fig, axes = plt.subplots(2, 1, figsize=(12, 7))
        fig.suptitle("RD-03E Gesture Recorder", fontsize=14, fontweight='bold')

        ax_raw  = axes[0]
        ax_filt = axes[1]

        line_raw,  = ax_raw.plot([], [], 'b-', lw=1.2, label='Raw Distance (cm)')
        line_filt, = ax_filt.plot([], [], 'g-', lw=1.5, label='Filtered')

        ax_raw.set_ylim(0, 250)
        ax_raw.set_xlim(0, PLOT_BUFFER_LEN)
        ax_raw.set_ylabel("Distance (cm)")
        ax_raw.set_title("Raw Signal")
        ax_raw.legend(loc='upper right')
        ax_raw.grid(True, alpha=0.3)

        ax_filt.set_ylim(0, 250)
        ax_filt.set_xlim(0, PLOT_BUFFER_LEN)
        ax_filt.set_ylabel("Distance (cm)")
        ax_filt.set_title("Filtered Signal")
        ax_filt.legend(loc='upper right')
        ax_filt.grid(True, alpha=0.3)

        status_text = ax_raw.text(5, 230, '', fontsize=10,
                                   color='red', fontweight='bold')

        def update(frame):
            self._drain_queue()
            cont = self._process_commands()
            if not cont:
                plt.close('all')
                return line_raw, line_filt

            # Continuous recording: auto-save every full window
            if self.recording and len(self.record_buf) >= WINDOW_SIZE:
                self._save_current_window()
                self.record_buf.clear()

            raw_data = np.array(list(self.raw_buf), dtype=np.float32)
            if len(raw_data) > 5:
                filt_data = apply_lowpass(raw_data)
            else:
                filt_data = raw_data

            x = np.arange(len(raw_data))
            line_raw.set_data(x, raw_data)
            line_filt.set_data(np.arange(len(filt_data)), filt_data)

            lbl = GESTURE_LABELS[self.current_label]
            cnt = self.sample_counts[self.current_label]
            status_text.set_text(f"Label: [{self.current_label}] {lbl}  |  Saved: {cnt}  |  ENTER=save  r=toggle_record")

            return line_raw, line_filt, status_text

        ani = animation.FuncAnimation(fig, update, interval=100, blit=False)
        plt.tight_layout()

        print("\n" + "="*50)
        print("  RD-03E GESTURE RECORDER STARTED")
        print("="*50)
        print("  Keys: 1=wave 2=push 3=hold")
        print("        4=move_up 5=move_down")
        print("  ENTER = save current window as sample")
        print("  r     = toggle continuous recording")
        print("  q     = quit")
        print("="*50 + "\n")
        self._print_progress()

        try:
            plt.show()
        except KeyboardInterrupt:
            pass
        finally:
            self.serial_reader.stop()
            print("\n[Done] Data saved to:", DATA_DIR)


# ─────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='RD-03E Gesture Recorder')
    parser.add_argument('--port',  default='COM9',   help='Serial port (e.g. COM9 or /dev/ttyUSB0)')
    parser.add_argument('--baud',  default=256000, type=int, help='Baud rate')
    args = parser.parse_args()

    recorder = GestureRecorder(args.port, args.baud)
    recorder.run()

if __name__ == '__main__':
    main()
