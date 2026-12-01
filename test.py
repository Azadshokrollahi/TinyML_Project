import tensorflow as tf
import numpy as np

# Load TensorFlow Lite model
interpreter = tf.lite.Interpreter(
    model_path="model.tflite"
)

# Allocate memory
interpreter.allocate_tensors()

# Get input and output information
input_info = interpreter.get_input_details()[0]
output_info = interpreter.get_output_details()[0]

# New motion measurement: 8
new_data = np.array([[0.8]], dtype=np.float32)

# Provide input
interpreter.set_tensor(
    input_info["index"],
    new_data
)

# Run inference
interpreter.invoke()

# Read prediction
prediction = interpreter.get_tensor(
    output_info["index"]
)

print("Occupancy probability:", prediction[0][0])

if prediction[0][0] > 0.5:
    print("Occupied")
else:
    print("Empty")
