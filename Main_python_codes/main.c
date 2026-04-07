/**
 * @file    main.c
 * @brief   RD-03E Gesture Recognition — STM32 Nucleo-F446RE
 *          Full deployment with TFLite Micro + SD card + LED output
 *
 * Hardware:
 *   MCU:   STM32F446RE  (Cortex-M4, 180 MHz, 512KB Flash, 128KB SRAM)
 *   UART2: RD-03E radar  (TX=PA2, RX=PA3)  @ 256000 baud
 *   UART3: Debug console (TX=PC10, RX=PC11) @ 115200 baud
 *   SPI1:  SD card module (SCK=PA5, MISO=PA6, MOSI=PA7, CS=PB6)
 *   LEDs:  PB0=LED1/wave, PB1=LED2/push, PB2=LED3/hold,
 *          PB3=LED4/up,   PB4=LED5/down
 *
 * Dependencies (add to CubeIDE project):
 *   1. TensorFlow Lite for Microcontrollers
 *      https://github.com/tensorflow/tflite-micro (copy source tree)
 *   2. FatFS (Middleware → FatFs in CubeMX, or copy from STM32Cube)
 *
 * Build steps:
 *   1. Create STM32CubeIDE project for NUCLEO-F446RE
 *   2. Enable UART2 (Async, 256000), UART3 (Async, 115200)
 *   3. Enable SPI1 (Full-Duplex Master), one GPIO CS pin
 *   4. Add FatFS middleware with SPI SD card driver
 *   5. Copy TFLite-Micro source into Core/Src/tflite/
 *   6. Copy this main.c + gesture_model_int8.h into Core/Src/
 *   7. Copy gesture_model_int8.tflite to SD card root as "model.tflite"
 *   8. Build and flash
 */

#include "main.h"
#include "fatfs.h"
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

/* TFLite Micro */
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/micro/micro_log.h"

/* ──────────────────────────────────────────────────────
 * Configuration
 * ────────────────────────────────────────────────────── */
#define WINDOW_SIZE         64U
#define N_FEATURES          5U
#define N_CLASSES           6U
#define RADAR_BAUD          256000U
#define DEBUG_BAUD          115200U
#define GESTURE_THRESHOLD   0.70f    /* Confidence threshold */
#define MIN_GESTURE_GAP_MS  1500U    /* Debounce: minimum ms between gestures */
#define TENSOR_ARENA_SIZE   (60 * 1024U)  /* 60 KB arena */
#define SD_MODEL_PATH       "model.tflite"

/* LED GPIO */
#define LED_GPIO_PORT   GPIOB
#define LED_WAVE_PIN    GPIO_PIN_0
#define LED_PUSH_PIN    GPIO_PIN_1
#define LED_HOLD_PIN    GPIO_PIN_2
#define LED_UP_PIN      GPIO_PIN_3
#define LED_DOWN_PIN    GPIO_PIN_4
#define LED_ALL_PINS    (LED_WAVE_PIN | LED_PUSH_PIN | LED_HOLD_PIN | \
                         LED_UP_PIN   | LED_DOWN_PIN)

/* Gesture IDs */
typedef enum {
    GESTURE_NONE     = 0,
    GESTURE_WAVE     = 1,
    GESTURE_PUSH     = 2,
    GESTURE_HOLD     = 3,
    GESTURE_MOVE_UP  = 4,
    GESTURE_MOVE_DOWN = 5
} GestureID;

static const char* gesture_names[N_CLASSES] = {
    "no_gesture", "wave", "push", "hold", "move_up", "move_down"
};

/* ──────────────────────────────────────────────────────
 * Peripheral handles (defined in CubeMX-generated code)
 * ────────────────────────────────────────────────────── */
extern UART_HandleTypeDef huart2;   /* RD-03E */
extern UART_HandleTypeDef huart3;   /* Debug  */

/* ──────────────────────────────────────────────────────
 * TFLite Micro globals
 * ────────────────────────────────────────────────────── */
static uint8_t tensor_arena[TENSOR_ARENA_SIZE] __attribute__((aligned(16)));
static const tflite::Model* tflite_model = nullptr;
static tflite::MicroInterpreter* interpreter = nullptr;
static TfLiteTensor* input_tensor  = nullptr;
static TfLiteTensor* output_tensor = nullptr;

/* ──────────────────────────────────────────────────────
 * Model buffer (loaded from SD card)
 * ────────────────────────────────────────────────────── */
#define MODEL_MAX_SIZE (200 * 1024U)   /* 200 KB max model size */
static uint8_t model_buffer[MODEL_MAX_SIZE] __attribute__((section(".ccmram")));
static uint32_t model_size = 0;

/* ──────────────────────────────────────────────────────
 * Signal buffers
 * ────────────────────────────────────────────────────── */
static float  raw_ring_buf[WINDOW_SIZE * 2];  /* Circular buffer */
static uint16_t ring_head = 0;
static uint16_t ring_count = 0;

static float  window_raw[WINDOW_SIZE];
static float  window_features[WINDOW_SIZE * N_FEATURES];

/* ──────────────────────────────────────────────────────
 * UART DMA receive buffer (5-byte RD-03E frame)
 * ────────────────────────────────────────────────────── */
#define RX_BUF_SIZE 128U
static uint8_t uart2_rx_buf[RX_BUF_SIZE];
static volatile uint8_t rx_frame_ready = 0;
static volatile uint16_t last_distance_cm = 0;
static volatile uint8_t  last_gesture_byte = 0;

/* ──────────────────────────────────────────────────────
 * Timing
 * ────────────────────────────────────────────────────── */
static uint32_t last_gesture_time = 0;


/* ============================================================
 * Debug printf via UART3
 * ============================================================ */
#ifdef __GNUC__
int __io_putchar(int ch) {
    HAL_UART_Transmit(&huart3, (uint8_t*)&ch, 1, 100);
    return ch;
}
#endif

#define DBG(fmt, ...) printf("[RD03E] " fmt "\r\n", ##__VA_ARGS__)


/* ============================================================
 * SD Card: Load model from file
 * ============================================================ */
static HAL_StatusTypeDef load_model_from_sd(void)
{
    FATFS fs;
    FIL   file;
    UINT  bytes_read;
    FRESULT fr;

    DBG("Mounting SD card...");
    fr = f_mount(&fs, "", 1);
    if (fr != FR_OK) {
        DBG("SD mount FAILED: %d", fr);
        return HAL_ERROR;
    }

    DBG("Opening %s...", SD_MODEL_PATH);
    fr = f_open(&file, SD_MODEL_PATH, FA_READ);
    if (fr != FR_OK) {
        DBG("File open FAILED: %d", fr);
        f_mount(NULL, "", 0);
        return HAL_ERROR;
    }

    FSIZE_t fsize = f_size(&file);
    if (fsize > MODEL_MAX_SIZE) {
        DBG("Model too large: %lu bytes (max %u)", (unsigned long)fsize, MODEL_MAX_SIZE);
        f_close(&file);
        f_mount(NULL, "", 0);
        return HAL_ERROR;
    }

    fr = f_read(&file, model_buffer, (UINT)fsize, &bytes_read);
    f_close(&file);
    f_mount(NULL, "", 0);

    if (fr != FR_OK || bytes_read != (UINT)fsize) {
        DBG("Read FAILED: fr=%d read=%u expected=%lu", fr, bytes_read, (unsigned long)fsize);
        return HAL_ERROR;
    }

    model_size = bytes_read;
    DBG("Model loaded: %lu bytes (%.1f KB)", (unsigned long)model_size, model_size / 1024.0f);
    return HAL_OK;
}


/* ============================================================
 * TFLite Micro initialisation
 * ============================================================ */
static HAL_StatusTypeDef init_tflite(void)
{
    tflite::InitializeTarget();

    tflite_model = tflite::GetModel(model_buffer);
    if (tflite_model->version() != TFLITE_SCHEMA_VERSION) {
        DBG("Schema version mismatch: model=%u lib=%u",
            tflite_model->version(), TFLITE_SCHEMA_VERSION);
        return HAL_ERROR;
    }

    /* Register only the ops we actually use — saves Flash */
    static tflite::MicroMutableOpResolver<10> resolver;
    resolver.AddConv2D();
    resolver.AddDepthwiseConv2D();
    resolver.AddFullyConnected();
    resolver.AddReshape();
    resolver.AddSoftmax();
    resolver.AddMul();
    resolver.AddAdd();
    resolver.AddPad();
    resolver.AddUnidirectionalSequenceLSTM();   /* covers GRU via LSTM */
    resolver.AddLogistic();

    static tflite::MicroInterpreter static_interpreter(
        tflite_model, resolver, tensor_arena, TENSOR_ARENA_SIZE);
    interpreter = &static_interpreter;

    TfLiteStatus status = interpreter->AllocateTensors();
    if (status != kTfLiteOk) {
        DBG("AllocateTensors FAILED");
        return HAL_ERROR;
    }

    input_tensor  = interpreter->input(0);
    output_tensor = interpreter->output(0);

    DBG("TFLite ready. Arena used: %u bytes", interpreter->arena_used_bytes());
    DBG("Input  shape: [%d, %d, %d]",
        input_tensor->dims->data[0],
        input_tensor->dims->data[1],
        input_tensor->dims->data[2]);
    DBG("Output shape: [%d, %d]",
        output_tensor->dims->data[0],
        output_tensor->dims->data[1]);

    return HAL_OK;
}


/* ============================================================
 * LED Control
 * ============================================================ */
static void led_off_all(void)
{
    HAL_GPIO_WritePin(LED_GPIO_PORT, LED_ALL_PINS, GPIO_PIN_RESET);
}

static void led_show_gesture(GestureID g)
{
    led_off_all();
    switch (g) {
        case GESTURE_WAVE:      HAL_GPIO_WritePin(LED_GPIO_PORT, LED_WAVE_PIN, GPIO_PIN_SET); break;
        case GESTURE_PUSH:      HAL_GPIO_WritePin(LED_GPIO_PORT, LED_PUSH_PIN, GPIO_PIN_SET); break;
        case GESTURE_HOLD:      HAL_GPIO_WritePin(LED_GPIO_PORT, LED_HOLD_PIN, GPIO_PIN_SET); break;
        case GESTURE_MOVE_UP:   HAL_GPIO_WritePin(LED_GPIO_PORT, LED_UP_PIN,   GPIO_PIN_SET); break;
        case GESTURE_MOVE_DOWN: HAL_GPIO_WritePin(LED_GPIO_PORT, LED_DOWN_PIN, GPIO_PIN_SET); break;
        default: break;  /* no_gesture: all off */
    }
}

static void led_blink_error(void)
{
    for (int i = 0; i < 6; i++) {
        HAL_GPIO_WritePin(LED_GPIO_PORT, LED_ALL_PINS, GPIO_PIN_SET);
        HAL_Delay(150);
        led_off_all();
        HAL_Delay(150);
    }
}


/* ============================================================
 * RD-03E Frame Parser
 * Protocol: 0xAA | dist_lo | dist_hi | gesture | 0x55
 * ============================================================ */
static uint8_t uart_raw_buf[256];
static uint16_t uart_raw_len = 0;

static void process_uart_byte(uint8_t byte)
{
    static uint8_t  frame[5];
    static uint8_t  frame_pos = 0;
    static uint8_t  synced = 0;

    if (!synced) {
        if (byte == 0xAA) {
            frame[0] = byte;
            frame_pos = 1;
            synced = 1;
        }
        return;
    }

    frame[frame_pos++] = byte;

    if (frame_pos == 5) {
        if (frame[0] == 0xAA && frame[4] == 0x55) {
            uint16_t dist = ((uint16_t)frame[2] << 8) | frame[1];  /* little-endian */
            last_distance_cm  = dist;
            last_gesture_byte = frame[3];
            rx_frame_ready    = 1;
        }
        synced    = 0;
        frame_pos = 0;
    }
}

/* UART2 RX interrupt callback */
void HAL_UART_RxCpltCallback(UART_HandleTypeDef *huart)
{
    if (huart->Instance == USART2) {
        /* Single-byte interrupt mode */
        process_uart_byte(uart_raw_buf[0]);
        HAL_UART_Receive_IT(&huart2, uart_raw_buf, 1);
    }
}


/* ============================================================
 * Signal Feature Engineering
 * Mirrors exactly what Part 3 Python does
 * ============================================================ */

static float moving_avg_buf[8];

static void ring_buffer_push(float val)
{
    raw_ring_buf[ring_head % (WINDOW_SIZE * 2)] = val;
    ring_head++;
    if (ring_count < WINDOW_SIZE * 2) ring_count++;
}

static uint8_t ring_buffer_get_window(float *out, uint16_t len)
{
    if (ring_count < len) return 0;
    uint32_t start = ring_head - len;
    for (uint16_t i = 0; i < len; i++) {
        out[i] = raw_ring_buf[(start + i) % (WINDOW_SIZE * 2)];
    }
    return 1;
}

/**
 * Butterworth low-pass filter (2nd order, fc=3Hz @ fs=20Hz)
 * Implemented as biquad IIR for embedded efficiency.
 * Coefficients pre-computed with Python scipy.signal.butter(2, 3/10, 'low')
 */
static void butter_lowpass_filter(const float *in, float *out, uint16_t n)
{
    /* b = [0.20657, 0.41314, 0.20657], a = [1, -0.36953, 0.19582] */
    static const float b[3] = {0.20657f, 0.41314f, 0.20657f};
    static const float a[2] = {-0.36953f, 0.19582f};
    float w[3] = {0};

    for (uint16_t i = 0; i < n; i++) {
        float wn = in[i] - a[0]*w[0] - a[1]*w[1];
        out[i]   = b[0]*wn + b[1]*w[0] + b[2]*w[1];
        w[1] = w[0];
        w[0] = wn;
    }
}

static float array_min(const float *arr, uint16_t n)
{
    float m = arr[0];
    for (uint16_t i = 1; i < n; i++) if (arr[i] < m) m = arr[i];
    return m;
}

static float array_max(const float *arr, uint16_t n)
{
    float m = arr[0];
    for (uint16_t i = 1; i < n; i++) if (arr[i] > m) m = arr[i];
    return m;
}

static void normalize_inplace(float *arr, uint16_t n)
{
    float mn = array_min(arr, n);
    float mx = array_max(arr, n);
    float rng = mx - mn;
    if (rng < 1e-6f) { for (uint16_t i=0;i<n;i++) arr[i]=0; return; }
    for (uint16_t i = 0; i < n; i++) arr[i] = (arr[i] - mn) / rng;
}

/**
 * Extract 5-channel feature tensor from raw WINDOW_SIZE signal.
 * Output: features[WINDOW_SIZE * N_FEATURES] in row-major order
 *         (timestep × channel)
 */
static void extract_features(const float *raw, float *features, uint16_t win)
{
    float filt[WINDOW_SIZE];

    /* Filter */
    butter_lowpass_filter(raw, filt, win);
    normalize_inplace(filt, win);

    /* Channel 0: filtered signal */
    for (uint16_t t = 0; t < win; t++)
        features[t * N_FEATURES + 0] = filt[t];

    /* Channel 1: 1st derivative */
    features[0 * N_FEATURES + 1] = 0.0f;
    for (uint16_t t = 1; t < win; t++)
        features[t * N_FEATURES + 1] = filt[t] - filt[t-1];

    /* Channel 2: 2nd derivative */
    features[0 * N_FEATURES + 2] = 0.0f;
    features[1 * N_FEATURES + 2] = 0.0f;
    for (uint16_t t = 2; t < win; t++)
        features[t * N_FEATURES + 2] = filt[t] - 2*filt[t-1] + filt[t-2];

    /* Channels 3 & 4: rolling mean & std (w=8) */
    for (uint16_t t = 0; t < win; t++) {
        uint16_t lo = (t >= 7) ? t - 7 : 0;
        uint16_t cnt = t - lo + 1;
        float sum = 0.0f, sum2 = 0.0f;
        for (uint16_t k = lo; k <= t; k++) { sum += filt[k]; sum2 += filt[k]*filt[k]; }
        float mean = sum / cnt;
        float std  = sqrtf(sum2/cnt - mean*mean + 1e-8f);
        features[t * N_FEATURES + 3] = mean;
        features[t * N_FEATURES + 4] = std;
    }

    /* Normalize each channel to [-1, 1] */
    for (uint8_t c = 0; c < N_FEATURES; c++) {
        float mx = 0;
        for (uint16_t t = 0; t < win; t++) {
            float v = fabsf(features[t * N_FEATURES + c]);
            if (v > mx) mx = v;
        }
        if (mx > 1e-8f) {
            for (uint16_t t = 0; t < win; t++)
                features[t * N_FEATURES + c] /= mx;
        }
    }
}


/* ============================================================
 * Quantize float features → INT8 for model input
 * ============================================================ */
static void features_to_int8(const float *features,
                               int8_t      *out,
                               uint32_t     n,
                               float        scale,
                               int32_t      zero_point)
{
    for (uint32_t i = 0; i < n; i++) {
        int32_t q = (int32_t)roundf(features[i] / scale) + zero_point;
        if (q > 127)  q = 127;
        if (q < -128) q = -128;
        out[i] = (int8_t)q;
    }
}


/* ============================================================
 * Run inference
 * Returns gesture ID (0–5), or -1 on error
 * ============================================================ */
static int8_t run_inference(float confidence_out[N_CLASSES])
{
    /* Quantize input */
    float inp_scale     = input_tensor->params.scale;
    int32_t inp_zero_pt = input_tensor->params.zero_point;
    uint32_t total      = WINDOW_SIZE * N_FEATURES;

    features_to_int8(window_features,
                     input_tensor->data.int8,
                     total, inp_scale, inp_zero_pt);

    /* Invoke */
    TfLiteStatus status = interpreter->Invoke();
    if (status != kTfLiteOk) {
        DBG("Inference FAILED");
        return -1;
    }

    /* Dequantize output */
    float out_scale     = output_tensor->params.scale;
    int32_t out_zero_pt = output_tensor->params.zero_point;
    int8_t best_class   = 0;
    float  best_conf    = -999.0f;

    for (uint8_t i = 0; i < N_CLASSES; i++) {
        float conf = (output_tensor->data.int8[i] - out_zero_pt) * out_scale;
        confidence_out[i] = conf;
        if (conf > best_conf) {
            best_conf  = conf;
            best_class = (int8_t)i;
        }
    }

    return best_class;
}


/* ============================================================
 * Sliding Window: accumulate radar frames, trigger inference
 * ============================================================ */
static uint32_t sample_count = 0;
static uint32_t last_sample_time = 0;

static GestureID process_new_sample(uint16_t dist_cm)
{
    /* Push to ring buffer */
    ring_buffer_push((float)dist_cm);
    sample_count++;

    /* Run inference every WINDOW_SIZE/2 new samples (50% overlap) */
    if (sample_count < WINDOW_SIZE) return GESTURE_NONE;
    if ((sample_count % (WINDOW_SIZE / 2)) != 0) return GESTURE_NONE;

    /* Get window */
    if (!ring_buffer_get_window(window_raw, WINDOW_SIZE)) return GESTURE_NONE;

    /* Feature extraction */
    extract_features(window_raw, window_features, WINDOW_SIZE);

    /* Inference */
    float confidence[N_CLASSES] = {0};
    int8_t predicted = run_inference(confidence);
    if (predicted < 0) return GESTURE_NONE;

    float best_conf = confidence[predicted];

    /* Threshold + debounce */
    if (best_conf >= GESTURE_THRESHOLD) {
        uint32_t now = HAL_GetTick();
        if (predicted != GESTURE_NONE ||
            (now - last_gesture_time) >= MIN_GESTURE_GAP_MS) {
            last_gesture_time = now;
            return (GestureID)predicted;
        }
    }

    return GESTURE_NONE;
}


/* ============================================================
 * GPIO Initialisation (call after CubeMX MX_GPIO_Init)
 * ============================================================ */
static void init_leds(void)
{
    __HAL_RCC_GPIOB_CLK_ENABLE();

    GPIO_InitTypeDef gpio = {0};
    gpio.Pin   = LED_ALL_PINS;
    gpio.Mode  = GPIO_MODE_OUTPUT_PP;
    gpio.Pull  = GPIO_NOPULL;
    gpio.Speed = GPIO_SPEED_FREQ_LOW;
    HAL_GPIO_Init(LED_GPIO_PORT, &gpio);
    led_off_all();
}


/* ============================================================
 * Application Entry (call from main() after HAL + clock init)
 * ============================================================ */
void RD03E_App_Run(void)
{
    DBG("=== RD-03E Gesture Recognition ===");
    DBG("STM32F446RE @ 180 MHz");

    /* LEDs */
    init_leds();

    /* Flash all LEDs on startup */
    HAL_GPIO_WritePin(LED_GPIO_PORT, LED_ALL_PINS, GPIO_PIN_SET);
    HAL_Delay(500);
    led_off_all();

    /* Load model from SD */
    if (load_model_from_sd() != HAL_OK) {
        DBG("FATAL: Cannot load model from SD card");
        led_blink_error();
        while (1) { HAL_Delay(1000); DBG("Insert SD with model.tflite and reset"); }
    }

    /* Init TFLite */
    if (init_tflite() != HAL_OK) {
        DBG("FATAL: TFLite init failed");
        led_blink_error();
        Error_Handler();
    }

    /* Start UART2 receive interrupt (1 byte at a time) */
    HAL_UART_Receive_IT(&huart2, uart_raw_buf, 1);

    DBG("Ready — listening for gestures...");

    /* ── Main loop ── */
    static GestureID last_shown = GESTURE_NONE;
    while (1)
    {
        if (rx_frame_ready) {
            rx_frame_ready = 0;
            uint16_t dist = last_distance_cm;
            /* uint8_t raw_gest = last_gesture_byte; */  /* available if needed */

            GestureID g = process_new_sample(dist);

            if (g != last_shown || g != GESTURE_NONE) {
                led_show_gesture(g);
                last_shown = g;

                if (g != GESTURE_NONE) {
                    DBG("GESTURE: %s (dist=%ucm)", gesture_names[g], dist);
                }
            }
        }
        /* Background tasks / RTOS yield can go here */
        __WFI();  /* Wait-for-interrupt: reduces power consumption */
    }
}


/* ============================================================
 * Standard main() — CubeMX generated stub
 * (Add RD03E_App_Run() call here after peripheral init)
 * ============================================================
 *
 * int main(void) {
 *     HAL_Init();
 *     SystemClock_Config();
 *     MX_GPIO_Init();
 *     MX_DMA_Init();
 *     MX_FATFS_Init();
 *     MX_SPI1_Init();
 *     MX_USART2_UART_Init();   <- RD-03E @ 256000
 *     MX_USART3_UART_Init();   <- Debug  @ 115200
 *     RD03E_App_Run();         <- Our app (never returns)
 *     while (1) {}
 * }
 */
