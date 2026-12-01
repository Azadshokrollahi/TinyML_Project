import tensorflow as tf

# Load trained model
model = tf.keras.models.load_model("model.keras")

# Create TensorFlow Lite converter
converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Convert model
tflite_model = converter.convert()

# Save converted model
with open("model.tflite", "wb") as f:
    f.write(tflite_model)

print("Conversion complete!")
print("Saved: model.tflite")
