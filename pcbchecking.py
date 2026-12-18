import serial
import time

arduino = serial.Serial(
    port="/dev/ttyUSB0",
    baudrate=115200,
    timeout=1
)

# Classic Nano boards may reset when
# the serial connection is opened.
time.sleep(2)

print("Arduino connected")

try:
    while True:
        message = arduino.readline().decode(
            "utf-8",
            errors="replace"
        ).strip()

        if message:
            print("Received:", message)

finally:
    arduino.close()