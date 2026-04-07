"""
RD-03E Gesture Recognition — Troubleshooting + 90%+ Accuracy Guide
===================================================================
"""

TROUBLESHOOTING = """
╔══════════════════════════════════════════════════════════════╗
║     RD-03E GESTURE RECOGNITION — TROUBLESHOOTING GUIDE      ║
╚══════════════════════════════════════════════════════════════╝

──────────────────────────────────────────────────────────────
1. SERIAL / HARDWARE ISSUES
──────────────────────────────────────────────────────────────
Problem: No data received from RD-03E
Fix:
  • Check wiring: RD-03E OT1(TX) → STM32 RX, RD-03E RX ← STM32 TX
  • Verify 5V supply (measure with multimeter — module needs 4.5–5.5V)
  • Confirm baud rate = 256000 (check with logic analyzer)
  • Try another serial cable — common source of noise/dropout

Problem: Garbled / random bytes
Fix:
  • Add 10µF capacitor between VCC and GND on the module
  • Use shielded cable; keep radar cable < 30 cm
  • Ensure common ground between radar and MCU

Problem: Distance always reads 0
Fix:
  • Module may need 100–200ms warm-up after power-on
  • Check OT2 vs OT1 — use OT1 (J2 Pin3) as primary TX

──────────────────────────────────────────────────────────────
2. POOR DETECTION ACCURACY
──────────────────────────────────────────────────────────────
Problem: Model confuses "wave" and "move_up"/"move_down"
Fix:
  • Collect more samples for each gesture in your specific
    installation environment (toilet, bare board, enclosure differ!)
  • Ensure consistent arm motion: vertical wave, not diagonal
  • Increase WINDOW_SIZE from 64 to 96 for more context

Problem: Too many false positives
Fix:
  • Increase CONFIDENCE_THRESHOLD from 0.70 to 0.80
  • Increase MIN_GESTURE_GAP_S from 1.5 to 2.0
  • Increase SMOOTH_VOTES from 3 to 5 (majority vote buffer)

Problem: Gestures not triggering at all
Fix:
  • Decrease CONFIDENCE_THRESHOLD to 0.60
  • Verify detection range: stay 0.5–1.0m from radar
  • Check that you're in the ±30° cone (see Section 7 of manual)
  • Wave arm should pass ABOVE the toilet flush hole center

Problem: Hold gesture misclassified as no_gesture
Fix:
  • "Hold" requires micro-motion within 0.3–1m range
  • Record hold samples while actually sitting still at desk
  • Add a minimum duration criterion: gesture must persist 3+ windows

──────────────────────────────────────────────────────────────
3. STM32 DEPLOYMENT ISSUES
──────────────────────────────────────────────────────────────
Problem: SD card mount fails
Fix:
  • Format SD card as FAT32 (not exFAT)
  • Use Class 10 SD card ≤ 32GB
  • Lower SPI baud to 6.25 MBit/s (APB2/16) during init phase
  • Check pull-up resistors on MISO line (10kΩ to 3.3V)

Problem: AllocateTensors() fails
Fix:
  • Increase TENSOR_ARENA_SIZE (try 80*1024 = 80KB)
  • Move model_buffer to CCMRAM (.ccmram section)
  • Reduce model: set GRU units 64→32 in part3, retrain

Problem: HardFault during inference
Fix:
  • Ensure tensor_arena is 16-byte aligned (__attribute__((aligned(16))))
  • Verify model was compiled for INT8 (not float) if using int8 input
  • Add stack canary: increase minimum stack size in linker script to 4096

Problem: Inference too slow (> 200ms)
Fix:
  • Enable CMSIS-NN: add TF_LITE_USE_CMSIS_NN to compiler defines
  • Enable FPU: -mfpu=fpv4-sp-d16 -mfloat-abi=hard in GCC flags
  • Reduce CNN filters: 128→64 in block 3, retrain

──────────────────────────────────────────────────────────────
4. TRAINING ISSUES
──────────────────────────────────────────────────────────────
Problem: Validation accuracy stuck at 60–70%
Fix:
  • Collect ≥ 200 REAL samples per class (synthetic helps but real wins)
  • Check your label assignments during recording
  • Try smaller model: remove one CNN block
  • Try longer window: WINDOW_SIZE = 96

Problem: Training accuracy 99% but val accuracy 50% (overfitting)
Fix:
  • Increase Dropout from 0.25→0.4 and 0.3→0.5
  • Add more augmentation (AUG_PER_SAMPLE = 15)
  • Reduce CNN filters: 128→64, 64→32
  • Use WINDOW_SIZE = 48 (less parameters)

Problem: Class imbalance errors during training
Fix:
  • Increase TARGET_PER_CLASS in part2_augmentation.py
  • Check that all gesture folders exist (even if empty)

──────────────────────────────────────────────────────────────
5. ENVIRONMENT-SPECIFIC ISSUES
──────────────────────────────────────────────────────────────
Problem: Works on bench but fails in toilet
Fix:
  • Re-record training data with module installed IN the toilet
  • The plastic enclosure changes signal reflections significantly
  • Use the RD-03E "silicon microshell" mode and retrain
  • Install at exactly 45° upward angle, 45cm height (per manual)

Problem: Interference from other 24GHz devices
Fix:
  • Keep > 2m separation from other 24GHz radar modules
  • Never face two radar modules at each other
  • Add metal backplate to shield rear lobe

"""

ACCURACY_TIPS = """
╔══════════════════════════════════════════════════════════════╗
║           HOW TO REACH 90%+ ACCURACY                        ║
╚══════════════════════════════════════════════════════════════╝

1. COLLECT MORE REAL DATA
   ─────────────────────
   • 500+ samples per class from the actual installation location
   • Vary: distance (0.5–1m), angle (±20°), user height, arm speed
   • Record 5+ different people if possible

2. ADVANCED FEATURE ENGINEERING
   ──────────────────────────────
   Beyond the 5 channels in Part 3, add:
   • FFT magnitude of the window (dominant frequency)
   • Peak count (number of local maxima)
   • Zero-crossing rate
   • Autocorrelation lag-1 coefficient
   • Signal energy: sum(x^2) / N
   • Kurtosis and skewness

   def add_spectral_features(window):
       fft = np.abs(np.fft.rfft(window))
       freqs = np.fft.rfftfreq(len(window), d=1/20)  # 20Hz sampling
       dominant_freq = freqs[np.argmax(fft[1:])+1]
       spectral_energy = np.sum(fft**2) / len(fft)
       return dominant_freq, spectral_energy

3. MULTI-SCALE CNN
   ────────────────
   Replace the single kernel-3 Conv blocks with parallel branches:
   • Branch A: kernel_size=3 (fine patterns)
   • Branch B: kernel_size=7 (medium patterns)
   • Branch C: kernel_size=15 (coarse patterns)
   Concatenate before GRU. This handles varying gesture speeds.

4. TEMPORAL SELF-ATTENTION
   ─────────────────────────
   Add after GRU to let model focus on important timesteps:

   from tensorflow.keras.layers import MultiHeadAttention, LayerNormalization
   # After GRU(64, return_sequences=True):
   x = MultiHeadAttention(num_heads=4, key_dim=16)(x, x)
   x = LayerNormalization()(x)

5. CONFIDENCE CALIBRATION
   ──────────────────────
   After training, calibrate softmax outputs using temperature scaling:

   from sklearn.calibration import CalibratedClassifierCV
   # Or implement temperature scaling:
   T = 1.5   # tune on validation set
   calibrated_probs = softmax(logits / T)

6. ENSEMBLE (HIGHEST ACCURACY)
   ─────────────────────────────
   Train 3 models with different seeds/architectures.
   Average their softmax outputs before taking argmax.
   On STM32: too heavy; use on PC validation only.

7. HARD NEGATIVE MINING
   ──────────────────────
   After initial training, find misclassified validation samples.
   Collect 50+ more real samples of each misclassified class.
   Retrain. Repeat until accuracy plateaus.

8. POST-PROCESSING: GESTURE STATE MACHINE
   ─────────────────────────────────────────
   Instead of raw sliding window output, use a state machine:
   
   States: IDLE → DETECTING → CONFIRMED → COOLDOWN
   
   IDLE:       no_gesture for 5+ consecutive windows
   DETECTING:  same non-zero class for 2+ consecutive windows
   CONFIRMED:  same class for 3+ consecutive windows → trigger LED
   COOLDOWN:   forced 1.5s gap, then back to IDLE
   
   This eliminates single-window noise spikes almost entirely.

"""

def print_full_guide():
    print(TROUBLESHOOTING)
    print(ACCURACY_TIPS)

if __name__ == '__main__':
    print_full_guide()
