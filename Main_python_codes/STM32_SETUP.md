/**
 * @file    stm32_project_setup.md
 * @brief   Complete STM32CubeIDE project setup guide
 */

# STM32CubeIDE Project Setup — RD-03E Gesture Recognition

## 1. Create Project

1. Open STM32CubeIDE → New STM32 Project
2. Board: NUCLEO-F446RE
3. Project name: `RD03E_Gesture`
4. Language: C++

---

## 2. CubeMX Peripheral Configuration

### Clock
- HCLK = 180 MHz (max for F446RE)
- APB1 = 45 MHz, APB2 = 90 MHz

### USART2 (RD-03E radar)
- Mode: Asynchronous
- Baud: 256000
- Word Length: 8 bits, No parity, 1 stop bit
- **Enable Global Interrupt**
- Pins: PA2 (TX), PA3 (RX)

### USART3 (Debug console)
- Mode: Asynchronous
- Baud: 115200
- Pins: PC10 (TX), PC11 (RX)

### SPI1 (SD card)
- Mode: Full-Duplex Master
- Baud: 12.5 MBit/s (APB2/8)
- Data Size: 8 bits
- CPOL = Low, CPHA = 1 Edge
- Pins: SCK=PA5, MISO=PA6, MOSI=PA7
- CS: PB6 — configure as GPIO Output, default HIGH

### GPIO (LEDs)
- PB0: GPIO_Output (LED1 / Wave)
- PB1: GPIO_Output (LED2 / Push)
- PB2: GPIO_Output (LED3 / Hold)
- PB3: GPIO_Output (LED4 / Move Up)
- PB4: GPIO_Output (LED5 / Move Down)

### FATFS Middleware
- CubeMX → Middleware → FATFS
- Interface: User-defined (SPI)
- MAX_SS = 512

---

## 3. Add TFLite Micro Sources

```
git clone https://github.com/tensorflow/tflite-micro.git
```

Copy into your project:
```
Core/
  Src/
    tflite/          <- copy tflite-micro/tensorflow/lite/ here
```

In CubeIDE:
- Right-click project → Properties → C/C++ Build → Settings
- Tool Settings → MCU GCC Compiler → Include paths:
  ```
  ${workspace_loc:/${ProjName}/Core/Src}
  ${workspace_loc:/${ProjName}/Core/Src/tflite}
  ```
- Add to C++ Compiler → Preprocessor defines:
  ```
  TF_LITE_STATIC_MEMORY
  CMSIS_NN
  ```

---

## 4. Linker Script Changes

Add CCM RAM region (used for model_buffer):

In `STM32F446RETX_FLASH.ld`, verify:
```ld
MEMORY {
  FLASH (rx)  : ORIGIN = 0x08000000, LENGTH = 512K
  RAM (xrw)   : ORIGIN = 0x20000000, LENGTH = 128K
  CCMRAM (rw) : ORIGIN = 0x10000000, LENGTH = 64K   /* extra RAM */
}

SECTIONS {
  .ccmram (NOLOAD) : {
    *(.ccmram)
    *(.ccmram*)
  } >CCMRAM AT> FLASH
}
```

---

## 5. SD Card Driver (user_diskio.c)

Replace the generated `user_diskio.c` with an SPI-based SD card driver.
Recommended: use the driver from
https://github.com/kiwih/cubeide-sd-card

Key functions to implement:
- `DSTATUS USER_initialize(BYTE pdrv)`
- `DRESULT USER_read(BYTE pdrv, BYTE *buff, DWORD sector, UINT count)`
- Uses SPI1 with PB6 as CS

---

## 6. Prepare SD Card

```
SD card root:
  model.tflite      <- copy from models/gesture_model_int8.tflite
```

Format SD card as FAT32 before copying.

---

## 7. Wiring Diagram

```
RD-03E J2               STM32 Nucleo-F446RE
──────────────────       ─────────────────────
Pin1 VCC  ──────────────  5V  (CN7 Pin5)
Pin2 GND  ──────────────  GND (CN7 Pin6)
Pin3 OT1 (TX) ──────────  PA3 / USART2_RX (CN10 Pin37)
Pin4 RX  ──────────────   PA2 / USART2_TX (CN10 Pin35)

SD Card Module          STM32
──────────────          ──────
VCC  ─────────────────  3.3V
GND  ─────────────────  GND
SCK  ─────────────────  PA5 (SPI1_SCK)
MISO ─────────────────  PA6 (SPI1_MISO)
MOSI ─────────────────  PA7 (SPI1_MOSI)
CS   ─────────────────  PB6

LEDs (with 330Ω resistor to GND)
──────────────────────────────────
LED1 (Wave)      ─────  PB0
LED2 (Push)      ─────  PB1
LED3 (Hold)      ─────  PB2
LED4 (Move Up)   ─────  PB3
LED5 (Move Down) ─────  PB4
```

---

## 8. Build & Flash

```bash
# In STM32CubeIDE:
# Project → Build Project   (Ctrl+B)
# Run → Debug                (F11)
# Or: Run → Run              (Ctrl+F11)
```

Expected debug output (USART3 @ 115200):
```
[RD03E] === RD-03E Gesture Recognition ===
[RD03E] STM32F446RE @ 180 MHz
[RD03E] Mounting SD card...
[RD03E] Opening model.tflite...
[RD03E] Model loaded: 45678 bytes (44.6 KB)
[RD03E] TFLite ready. Arena used: 38192 bytes
[RD03E] Input  shape: [1, 64, 5]
[RD03E] Output shape: [1, 6]
[RD03E] Ready — listening for gestures...
[RD03E] GESTURE: wave (dist=85cm)
```

---

## 9. Memory Budget (typical INT8 model)

| Region     | Used      | Available |
|------------|-----------|-----------|
| Flash      | ~120 KB   | 512 KB    |
| Model      | ~45 KB    | (CCMRAM)  |
| Arena      | ~38 KB    | 64 KB     |
| Stack/OS   | ~8 KB     | —         |
| Total RAM  | ~90 KB    | 128 KB    |
