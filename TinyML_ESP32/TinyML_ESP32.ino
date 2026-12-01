#include <Arduino.h>

// Main header of the TensorFlow Lite Micro Arduino library.
// Library: Chirale_TensorFlowLite (https://github.com/spaziochirale/Chirale_TensorFlowLite), supports ESP32.
// If you use a different TFLM library, replace this line with that library's main header.
#include <Chirale_TensorFlowLite.h>

#include "model.h"

// TensorFlow Lite Micro headers
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

// =====================================================
// 1. Reserve SRAM for inference
// =====================================================

constexpr int arena_size = 16 * 1024;

alignas(16) uint8_t tensor_arena[arena_size];

// =====================================================
// 2. Declare model and interpreter
// =====================================================

const tflite::Model* ml_model = nullptr;

tflite::MicroInterpreter* interpreter = nullptr;

// =====================================================
// 3. Declare input and output tensors
// =====================================================

TfLiteTensor* input = nullptr;

TfLiteTensor* output = nullptr;

// =====================================================
// 4. Register neural network operations
// =====================================================

tflite::MicroMutableOpResolver<2> resolver;

// =====================================================
// 5. Setup: Runs once when ESP32 starts
// =====================================================

void setup() {

    Serial.begin(115200);

    delay(1000);

    Serial.println("Starting TinyML...");

    // Access trained model from Flash
    ml_model = tflite::GetModel(model_data);

    // Check model version
    if (ml_model->version() != TFLITE_SCHEMA_VERSION) {

        Serial.println("Model version mismatch!");

        while (true) {
            delay(1000);
        }
    }

    // Register required operations
    resolver.AddFullyConnected();
    resolver.AddLogistic();

    // Create inference engine
    static tflite::MicroInterpreter micro_interpreter(
        ml_model,
        resolver,
        tensor_arena,
        arena_size
    );

    interpreter = &micro_interpreter;

    // Allocate tensors in SRAM
    if (interpreter->AllocateTensors() != kTfLiteOk) {

        Serial.println("Tensor allocation failed!");

        while (true) {
            delay(1000);
        }
    }

    // Get input and output tensors
    input = interpreter->input(0);

    output = interpreter->output(0);

    // Verify that the model uses float32 tensors
    if (input->type != kTfLiteFloat32 ||
        output->type != kTfLiteFloat32) {

        Serial.println("Unexpected tensor type!");

        while (true) {
            delay(1000);
        }
    }

    Serial.println("TinyML is ready!");
}

// =====================================================
// 6. Loop: Runs repeatedly
// =====================================================

void loop() {

    // Simulated motion sensor measurement
    float motion = 8.0f;

    // Normalize as during training
    float normalized_motion = motion / 10.0f;

    // Store input in SRAM
    input->data.f[0] = normalized_motion;

    // Execute inference using ESP32 CPU
    if (interpreter->Invoke() != kTfLiteOk) {

        Serial.println("Inference failed!");

        delay(2000);

        return;
    }

    // Read prediction from output tensor
    float prediction = output->data.f[0];

    // Display sensor measurement
    Serial.print("Motion: ");
    Serial.println(motion);

    // Display model prediction
    Serial.print("Occupancy probability: ");
    Serial.println(prediction);

    // Classification
    if (prediction > 0.5f) {

        Serial.println("Occupied");

    } else {

        Serial.println("Empty");
    }

    Serial.println("----------------------");

    delay(2000);
}
