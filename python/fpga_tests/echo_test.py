import serial, os, time

PORT = "/dev/ttyUSB1"
BAUD = 1000000

ser = serial.Serial(PORT, BAUD, timeout=2, exclusive=True)
time.sleep(0.1)
ser.reset_input_buffer()

def echo(data):
    ser.write(data)
    return ser.read(len(data))

for CH in [64, 128, 256, 384, 1024]:
    ser.reset_input_buffer()
    errs = 0
    for _ in range(20):
        d = os.urandom(CH)
        b = echo(d)
        errs += sum(1 for x, y in zip(d, b) if x != y) + (CH - len(b))
    print(f"chunk {CH:4d}: wrong {errs}/{20*CH}")

ser.close()