/*
 * STM32 LED Control via Serial Commands
 * Receives commands from PC: W, P, H, U, D for gestures
 * Lights corresponding LEDs
 *
 * Hardware: STM32F446RE (or similar)
 * - UART2: PA2 (TX), PA3 (RX) - connect to PC
 * - LEDs: PA5 (Wave), PA6 (Push), PA7 (Hold), PB0 (Move Up), PB1 (Move Down)
 */

#include "main.h"
#include <string.h>

// UART handle
UART_HandleTypeDef huart2;

// LED pins
#define LED_WAVE    GPIO_PIN_5  // PA5
#define LED_PUSH    GPIO_PIN_6  // PA6
#define LED_HOLD    GPIO_PIN_7  // PA7
#define LED_MOVE_UP GPIO_PIN_0  // PB0
#define LED_MOVE_DN GPIO_PIN_1  // PB1

void SystemClock_Config(void);
static void MX_GPIO_Init(void);
static void MX_USART2_UART_Init(void);

int main(void) {
    HAL_Init();
    SystemClock_Config();
    MX_GPIO_Init();
    MX_USART2_UART_Init();

    uint8_t rx_data;

    while (1) {
        // Receive command
        if (HAL_UART_Receive(&huart2, &rx_data, 1, 100) == HAL_OK) {
            // Turn off all LEDs first
            HAL_GPIO_WritePin(GPIOA, LED_WAVE | LED_PUSH | LED_HOLD, GPIO_PIN_RESET);
            HAL_GPIO_WritePin(GPIOB, LED_MOVE_UP | LED_MOVE_DN, GPIO_PIN_RESET);

            // Light corresponding LED
            switch (rx_data) {
                case 'W':  // Wave
                    HAL_GPIO_WritePin(GPIOA, LED_WAVE, GPIO_PIN_SET);
                    break;
                case 'P':  // Push
                    HAL_GPIO_WritePin(GPIOA, LED_PUSH, GPIO_PIN_SET);
                    break;
                case 'H':  // Hold
                    HAL_GPIO_WritePin(GPIOA, LED_HOLD, GPIO_PIN_SET);
                    break;
                case 'U':  // Move Up
                    HAL_GPIO_WritePin(GPIOB, LED_MOVE_UP, GPIO_PIN_SET);
                    break;
                case 'D':  // Move Down
                    HAL_GPIO_WritePin(GPIOB, LED_MOVE_DN, GPIO_PIN_SET);
                    break;
            }
        }
    }
}

void SystemClock_Config(void) {
    // Standard clock config for STM32F446RE
    RCC_OscInitTypeDef RCC_OscInitStruct = {0};
    RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

    __HAL_RCC_PWR_CLK_ENABLE();
    __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE1);

    RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSI;
    RCC_OscInitStruct.HSIState = RCC_HSI_ON;
    RCC_OscInitStruct.HSICalibrationValue = RCC_HSICALIBRATION_DEFAULT;
    RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
    RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSI;
    RCC_OscInitStruct.PLL.PLLM = 16;
    RCC_OscInitStruct.PLL.PLLN = 336;
    RCC_OscInitStruct.PLL.PLLP = RCC_PLLP_DIV4;
    RCC_OscInitStruct.PLL.PLLQ = 4;
    HAL_RCC_OscConfig(&RCC_OscInitStruct);

    RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_SYSCLK
                                  | RCC_CLOCKTYPE_PCLK1 | RCC_CLOCKTYPE_PCLK2;
    RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
    RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
    RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV2;
    RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV1;
    HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_2);
}

static void MX_USART2_UART_Init(void) {
    huart2.Instance = USART2;
    huart2.Init.BaudRate = 115200;
    huart2.Init.WordLength = UART_WORDLENGTH_8B;
    huart2.Init.StopBits = UART_STOPBITS_1;
    huart2.Init.Parity = UART_PARITY_NONE;
    huart2.Init.Mode = UART_MODE_TX_RX;
    huart2.Init.HwFlowCtl = UART_HWCONTROL_NONE;
    huart2.Init.OverSampling = UART_OVERSAMPLING_16;
    HAL_UART_Init(&huart2);
}

static void MX_GPIO_Init(void) {
    GPIO_InitTypeDef GPIO_InitStruct = {0};

    __HAL_RCC_GPIOA_CLK_ENABLE();
    __HAL_RCC_GPIOB_CLK_ENABLE();

    // LED pins
    GPIO_InitStruct.Pin = LED_WAVE | LED_PUSH | LED_HOLD;
    GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
    GPIO_InitStruct.Pull = GPIO_NOPULL;
    GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
    HAL_GPIO_Init(GPIOA, &GPIO_InitStruct);

    GPIO_InitStruct.Pin = LED_MOVE_UP | LED_MOVE_DN;
    HAL_GPIO_Init(GPIOB, &GPIO_InitStruct);

    // UART pins
    GPIO_InitStruct.Pin = GPIO_PIN_2 | GPIO_PIN_3;
    GPIO_InitStruct.Mode = GPIO_MODE_AF_PP;
    GPIO_InitStruct.Pull = GPIO_PULLUP;
    GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_VERY_HIGH;
    GPIO_InitStruct.Alternate = GPIO_AF7_USART2;
    HAL_GPIO_Init(GPIOA, &GPIO_InitStruct);
}