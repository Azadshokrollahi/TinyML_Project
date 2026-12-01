import numpy as np
import tensorflow as tf

# Training data
X = np.array([
    [0], [1], [2], [3], [5], [8], [10]
], dtype=np.float32)

y = np.array([
    0, 0, 0, 0, 1, 1, 1
], dtype=np.float32)

# Normalize
X = X / 10.0

# Create model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(1,)),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(0.05),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Train model
model.fit(X, y, epochs=500, verbose=0)

# Save trained model
model.save("model.keras")

print("Training complete!")
print("Saved: model.keras")
