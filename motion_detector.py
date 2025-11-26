import cv2
import numpy as np
import argparse
import os
from collections import deque
from datetime import datetime
import imutils
import math
import threading

import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

# EMAIL SETTINGS
EMAIL_SENDER = "usert02022000@gmail.com"
EMAIL_PASSWORD = "bzzzkqekjvrigjvo"
EMAIL_RECEIVER = "gayatrit@uvxcel.com"

def send_motion_email():
    try:
        subject = "Motion Detected Alert!"
        body = "Motion has been detected and recording has started."

        msg = MIMEMultipart()
        msg["From"] = EMAIL_SENDER
        msg["To"] = EMAIL_RECEIVER
        msg["Subject"] = subject

        msg.attach(MIMEText(body, "plain"))

        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(EMAIL_SENDER, EMAIL_PASSWORD)
        server.sendmail(EMAIL_SENDER, EMAIL_RECEIVER, msg.as_string())
        server.quit()

        print("Email sent successfully!")

    except Exception as e:
        print(f"Email sending failed: {e}")

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def clamp(v, low, high):
    return max(low, min(high, v))

class MotionRecorder:
    def __init__(self, input_source, output_dir="clips", resize_width=640,
                 min_area=800, sensitivity=15, pre_buffer_secs=1.0, post_buffer_secs=2.5,
                 codec='XVID'):
        
        # Input source (0 for webcam or video path as string)
        self.input_source = int(input_source) if isinstance(input_source, str) and input_source.isdigit() else input_source
        self.output_dir = output_dir
        ensure_dir(output_dir)

        self.resize_width = resize_width
        self.min_area = int(min_area)
        self.sensitivity = int(sensitivity)
        self.pre_buffer_secs = float(pre_buffer_secs)
        self.post_buffer_secs = float(post_buffer_secs)
        self.codec = codec

        # Reading Video Input
        self.cam = cv2.VideoCapture(self.input_source)
        if not self.cam.isOpened():
            raise RuntimeError(f"Cannot open video source: {input_source}")

        # Read FPS (fallback if missing)
        fps = self.cam.get(cv2.CAP_PROP_FPS)
        if fps == 0 or math.isnan(fps):
            fps = 20.0
        self.fps = fps

        # Pre-buffer to store frames BEFORE motion starts
        max_pre_frames = max(1, int(self.pre_buffer_secs * self.fps))
        self.pre_buffer = deque(maxlen=max_pre_frames)

        # Strong background subtraction ,Detects moving objects using foreground mask.
        self.backSub = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=40, detectShadows=True)

        # Recording state
        self.recording = False
        self.recorded_frames = []   # full frames
        self.recorded_bboxes = []   # bounding box per frame
        self.motion_end_time = None

        print(f"Opened source. FPS={self.fps:.2f}, pre-buffer frames={max_pre_frames}")

    # motion Detection Loop
    def process(self):
        while True:
            grabbed, frame = self.cam.read()
            if not grabbed:
                print("End of video or cannot grab frame.")
                if self.recording:
                    self._finalize_clip()
                break

            frame = imutils.resize(frame, width=self.resize_width)
            h, w = frame.shape[:2]
            self.pre_buffer.append(frame.copy())

            # Apply background subtraction for motion
            fg_mask = self.backSub.apply(frame)

            thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)[1]
            thresh = cv2.dilate(thresh, None, iterations=2)
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))

            # Find contours
            contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            motion_detected = False
            frame_bboxes = []

            for c in contours:
                if cv2.contourArea(c) < self.min_area:
                    continue
                (x, y, w, h) = cv2.boundingRect(c)
                frame_bboxes.append((x, y, x+w, y+h))
                motion_detected = True
                # cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

            now = datetime.now()

            # Trigger Recording & Email
            if motion_detected:
                if not self.recording:
                    print(f"[{now.strftime('%Y-%m-%d %H:%M:%S')}] Motion Detected → Recording Started")
                    # send_motion_email()
                    threading.Thread(target=send_motion_email).start()
                    self.recording = True
                    self.recorded_frames = list(self.pre_buffer)
                    self.recorded_bboxes = [None] * len(self.recorded_frames)

                self.recorded_frames.append(frame.copy())
                union_box = self._union_bboxes(frame_bboxes)
                self.recorded_bboxes.append(union_box)
                self.motion_end_time = now.timestamp() + self.post_buffer_secs

            else:
                if self.recording:
                    self.recorded_frames.append(frame.copy())
                    self.recorded_bboxes.append(None)

                    if now.timestamp() > self.motion_end_time:
                        print(f"[{now.strftime('%Y-%m-%d %H:%M:%S')}] Motion Stopped → Saving Clip")
                        self._finalize_clip()

            # OPTIONAL live display (disabled)
            # cv2.imshow("Thresh", thresh)
            # cv2.imshow("Live", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                if self.recording:
                    self._finalize_clip()
                break

        self.cam.release()
        cv2.destroyAllWindows()

    def _union_bboxes(self, bboxes):
        if not bboxes:
            return None
        x1 = min(b[0] for b in bboxes)
        y1 = min(b[1] for b in bboxes)
        x2 = max(b[2] for b in bboxes)
        y2 = max(b[3] for b in bboxes)
        return (x1, y1, x2, y2)

    # Finalize and save the recorded clip
    def _finalize_clip(self):
        bboxes = [b for b in self.recorded_bboxes if b is not None]
        if not bboxes:
            print("No valid motion found. Skipping.")
            self.recording = False
            return

        ux1, uy1, ux2, uy2 = min([b[0] for b in bboxes]), min([b[1] for b in bboxes]), max([b[2] for b in bboxes]), max([b[3] for b in bboxes])

        pad_x = int((ux2 - ux1) * 0.1)
        pad_y = int((uy2 - uy1) * 0.1)

        h, w = self.recorded_frames[0].shape[:2]
        x1 = clamp(ux1 - pad_x, 0, w-1)
        y1 = clamp(uy1 - pad_y, 0, h-1)
        x2 = clamp(ux2 + pad_x, 0, w-1)
        y2 = clamp(uy2 + pad_y, 0, h-1)

        crop_w, crop_h = x2 - x1, y2 - y1
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(self.output_dir, f"motion_{timestamp}.avi")

        writer = cv2.VideoWriter(filename, cv2.VideoWriter_fourcc(*self.codec), self.fps, (crop_w, crop_h))
        for frame in self.recorded_frames:
            crop = frame[y1:y2, x1:x2]
            writer.write(crop)
        writer.release()

        print(f"✔ Clip Saved: {filename}")
        self.recording = False
        self.recorded_frames.clear()
        self.recorded_bboxes.clear()
        self.motion_end_time = None


# Command Line Arguments
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", "-i", default=r"C:\Users\admin\Downloads\motion.mp4")
    p.add_argument("--output-dir", "-o", default="clips")
    p.add_argument("--resize-width", type=int, default=640)
    p.add_argument("--min-area", type=int, default=800)
    p.add_argument("--sensitivity", type=int, default=15)
    p.add_argument("--pre-buffer", type=float, default=1.0)
    p.add_argument("--post-buffer", type=float, default=2.5)
    p.add_argument("--codec", default="XVID")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    mr = MotionRecorder(args.input, args.output_dir, args.resize_width, args.min_area, args.sensitivity, args.pre_buffer, args.post_buffer, args.codec)
    mr.process()
