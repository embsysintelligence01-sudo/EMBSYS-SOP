
import serial
import time

PORT = "/dev/ttyUSB0"
BAUD_RATE = 115200

arduino = serial.Serial(PORT, BAUD_RATE, timeout=0.1)

print("Connecting to Arduino...")
time.sleep(2)

def send(command):
    arduino.write((command + "\n").encode())
    print("Sent:", command)

send("SYNC")
send("STATE,0,EMBSYS PCB TEST,Press SW1-SW4")

last_ping = time.monotonic()

led_mapping = {
    "SW1": 1,
    "SW2": 2,
    "SW3": 4,
    "SW4": 7
}

print("Arduino connected.")
print("Press any PCB button.")

try:
    while True:

        # Maintain heartbeat
        if time.monotonic() - last_ping >= 1:
            send("PING")
            last_ping = time.monotonic()

        # Receive Arduino messages
        message = arduino.readline().decode(
            "utf-8", errors="replace"
        ).strip()

        if not message:
            continue

        print("Received:", message)

        parts = message.split(",")

        if parts[0] == "HELLO":
            send("SYNC")
            send("STATE,0,EMBSYS PCB TEST,Press SW1-SW4")

        elif parts[0] == "BTN" and len(parts) == 4:

            sequence = parts[1]
            button = parts[2]
            action = parts[3]

            send(f"ACK,{sequence}")

            if button in led_mapping:
                led = led_mapping[button]

                send(
                    f"STATE,{led},{button} {action},PCB TEST ONLY"
                )

except KeyboardInterrupt:
    print("\nStopping PCB test...")

finally:
    arduino.close()
