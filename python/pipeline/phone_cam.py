"""Low-latency phone camera reader.

Test alone :  python phone_cam.py http://192.168.1.50:8080/video
In pipeline:  from phone_cam import PhoneCam
              cam = PhoneCam("http://192.168.1.50:8080/video")
              ok, frame = cam.read()      # same usage as cv2.VideoCapture
"""
import sys
import threading
import time

import cv2


class PhoneCam:
    """A background thread drains the stream and keeps only the newest frame.

    read() waits for a frame that has not been returned before, so a slow
    consumer (YOLO + FPGA) skips old frames instead of falling behind.
    """

    def __init__(self, url, retry_s=1.0):
        self.url = url
        self.retry_s = retry_s
        self.frame = None
        self.seq = 0          # frames received from the phone
        self.last_read = 0    # seq of the last frame handed out
        self.running = True
        self.cond = threading.Condition()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            cap = cv2.VideoCapture(self.url)
            while self.running and cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                with self.cond:
                    self.frame = frame
                    self.seq += 1
                    self.cond.notify_all()
            cap.release()
            if self.running:
                print("[PhoneCam] no stream, retrying", self.url)
                time.sleep(self.retry_s)

    def read(self, timeout=5.0):
        with self.cond:
            fresh = self.cond.wait_for(lambda: self.seq > self.last_read, timeout)
            if not fresh:
                return False, None
            self.last_read = self.seq
            return True, self.frame.copy()

    def isOpened(self):
        return self.running

    def release(self):
        self.running = False
        self.thread.join(timeout=2)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python phone_cam.py http://PHONE_IP:8080/video")
    cam = PhoneCam(sys.argv[1])
    n, t0, fps = 0, time.time(), 0.0
    while True:
        ok, frame = cam.read()
        if not ok:
            print("No frame for 5 s. Check the IP, the Wi-Fi and the app.")
            continue
        n += 1
        if time.time() - t0 >= 1:
            fps, n, t0 = n / (time.time() - t0), 0, time.time()
        h, w = frame.shape[:2]
        cv2.putText(frame, f"{w}x{h}  {fps:.1f} fps", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("phone (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cam.release()
    cv2.destroyAllWindows()