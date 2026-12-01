from pathlib import Path

# Read TensorFlow Lite model
data = Path("model.tflite").read_bytes()

# Generate C header
with open("model.h", "w") as f:
    f.write("#pragma once\n\n")
    f.write("alignas(16) const unsigned char model_data[] = {\n")

    for i in range(0, len(data), 12):
        chunk = data[i:i+12]
        values = ", ".join(
            f"0x{byte:02x}" for byte in chunk
        )
        f.write("    " + values + ",\n")

    f.write("};\n")
    f.write(
        f"const unsigned int model_size = {len(data)};\n"
    )

print("Created model.h")
