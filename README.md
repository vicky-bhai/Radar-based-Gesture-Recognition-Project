# 🚀 RD-03E Radar-Based Hand Gesture Recognition

### STM32 Nucleo-F446RE + 24GHz Doppler Radar + Deep Learning

---

## 📌 Overview

This project implements a **real-time hand gesture recognition system** using the **RD-03E Doppler radar module** and an **STM32 Nucleo-F446RE**.

Unlike fully embedded AI systems, this design uses a **hybrid architecture**:

* 🧠 **PC runs the deep learning model**
* 🔌 **STM32 handles real-time hardware control (LEDs)**

This approach simplifies deployment while maintaining high accuracy (≥80%).

---

## 🧠 System Architecture

```id="arch1"
RD-03E Radar → PC (Python + ML Model) → STM32 (UART) → LEDs
```

### Workflow:

1. Radar sends motion data → PC
2. PC processes signal + predicts gesture
3. PC sends gesture label → STM32 via UART
4. STM32 lights corresponding LED

---

## 🎯 Features

* 📡 Real-time radar signal acquisition
* 📊 Live signal visualization
* 🧠 Deep learning inference on PC
* ⚡ Fast UART communication to STM32
* 💡 LED-based gesture indication
* 🔁 Full pipeline: Data → Training → Real-time prediction

---

## 🖐️ Supported Gestures

| Label | Gesture    |
| ----- | ---------- |
| 0     | No Gesture |
| 1     | Wave       |
| 2     | Push       |
| 3     | Hold       |
| 4     | Move Up    |
| 5     | Move Down  |

---

## 📂 Project Structure

```id="arch2"
rd03e_gesture/
├── part1_data_recorder.py      # Record dataset
├── part2_augmentation.py       # Data augmentation
├── part3_train_model.py        # Train model
├── part4_tflite_convert.py     # (Optional, not used in this setup)
├── part5_stm32/
│   ├── main.c                  # STM32 LED control code
│   └── STM32_SETUP.md          # Wiring + setup
├── part6_realtime_predict.py   # LIVE prediction + UART output
└── bonus_troubleshooting.py
```

---

## ⚙️ Installation

```bash id="inst1"
pip install pyserial matplotlib numpy scipy tensorflow scikit-learn seaborn
```

---

## 🧪 Full Workflow

### 1️⃣ Record Dataset

```bash id="step1"
python part1_data_recorder.py --port COM9 --baud 256000
```

* Press `0–5` → select gesture
* Press `ENTER` → save sample
* Collect **200–500 samples per gesture**

---

### 2️⃣ Data Augmentation

```bash id="step2"
python part2_augmentation.py
```

---

### 3️⃣ Train Model

```bash id="step3"
python part3_train_model.py
```

Outputs:

* Trained model (`.h5`)
* Accuracy + confusion matrix

---

### 4️⃣ Real-Time Prediction (PC → STM32)

```bash id="step4"
python part6_realtime_predict.py --port COM9 --baud 256000
```

This script:

* Runs model inference on PC
* Sends predicted label via UART to STM32

---

## 🔌 STM32 Role (IMPORTANT)

STM32 **does NOT run the model**.

It only:

* Receives gesture label via UART
* Maps label → LED output

---

## 💡 Gesture → LED Mapping

| Gesture    | LED  |
| ---------- | ---- |
| Wave       | LED1 |
| Push       | LED2 |
| Hold       | LED3 |
| Move Up    | LED4 |
| Move Down  | LED5 |
| No Gesture | OFF  |

---

## 🧠 Model Architecture

```id="arch3"
Input → CNN Layers → GRU Layers → Dense → Softmax
```

* CNN extracts motion patterns
* GRU captures temporal sequence
* Optimized for radar time-series

---

## 📊 Performance

| Metric    | Value  |
| --------- | ------ |
| Accuracy  | 80–92% |
| Latency   | Low    |
| Real-time | Yes    |

---

## ⚠️ Tips for Best Results

* Keep gestures consistent
* Avoid background motion
* Maintain fixed distance (~50–100 cm)
* Record diverse samples
* Minimum **300 samples per class**

---

## 🛠️ Troubleshooting

```bash id="trouble"
python bonus_troubleshooting.py
```

Common issues:

* No serial → check COM port
* Wrong predictions → improve dataset
* No LED response → check UART wiring

---

## 🚀 Future Improvements

* Fully embedded inference (TensorFlow Lite Micro)
* Wireless communication (Bluetooth/WiFi)
* Gesture segmentation in continuous stream

---

## 👨‍💻 Author

Vikram Prem Kumar

