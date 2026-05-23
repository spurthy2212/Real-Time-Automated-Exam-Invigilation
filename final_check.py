from flask import Flask, render_template, Response, request, redirect, url_for, jsonify
from flask import Flask, render_template, Response, redirect, url_for
import cv2
import numpy as np
import dlib
import face_recognition
import time
import winsound
import os
import argparse
import dlib
import math
import threading
import imutils
import sys
import queue

app = Flask(__name__)

log_queue = queue.Queue()


def print(*args, **kwargs):
    text = " ".join(str(a) for a in args)
    log_queue.put(text)
    sys.stdout.write(text + "\n")

vs = cv2.VideoCapture(0)
vs.release()   

output_frame = None
lock = None

# Load YOLO
labelsPath = os.path.sep.join(["yolo-coco/coco.names"])
LABELS = open(labelsPath).read().strip().split("\n")
np.random.seed(42)
COLORS = np.random.randint(0, 255, size=(len(LABELS), 3), dtype="uint8")
weightsPath = os.path.sep.join(["yolo-coco/yolov3.weights"])
configPath = os.path.sep.join(["yolo-coco/yolov3.cfg"])
net = cv2.dnn.readNetFromDarknet(configPath, weightsPath)
ln = net.getLayerNames()
ln = [ln[i - 1] for i in net.getUnconnectedOutLayers()]


input1 = face_recognition.load_image_file("ram.jpeg")
navya_face_encoding = face_recognition.face_encodings(input1)[0]
known_face_encodings = [navya_face_encoding]
known_face_names = ["ram"]
input2 = face_recognition.load_image_file("uday.jpeg")
uday_face_encoding = face_recognition.face_encodings(input2)[0]
known_face_encodings = [uday_face_encoding]
known_face_names = ["uday"]

landmarkModelFile = 'shape_predictor_68_face_landmarks.dat'
faceBBoxDetector = dlib.get_frontal_face_detector()
landmarksPredictor = dlib.shape_predictor(landmarkModelFile)
landmarks3d = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -330.0, -65.0),
    (-225.0, 170.0, -135.0),
    (225.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0),
    (150.0, -150.0, -125.0)
])
landmarks2dIdx = np.array((33, 8, 36, 45, 48, 54), dtype=np.uint32)

def getCameraMatrix(imgSize):
    focalLength = imgSize[1]
    center = (imgSize[1] / 2, imgSize[0] / 2)
    cameraMat = np.array([
        (focalLength, 0, center[0]),
        (0, focalLength, center[1]),
        (0, 0, 1)
    ], dtype=np.float64)
    return cameraMat

def rotationMatrixToEulerAngles(R):
    def isRotationMatrix(R):
        Rt = np.transpose(R)
        shouldBeIdentity = np.dot(Rt, R)
        I = np.identity(3, dtype=R.dtype)
        n = np.linalg.norm(I - shouldBeIdentity)
        return n < 1e-6

    assert(isRotationMatrix(R))
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-6
    if not singular:
        x = math.atan2(R[2, 1], R[2, 2])
        y = math.atan2(-R[2, 0], sy)
        z = math.atan2(R[1, 0], R[0, 0])
    else:
        x = math.atan2(-R[1, 2], R[1, 1])
        y = math.atan2(-R[2, 0], sy)
        z = 0
    x *= 180.0 / np.pi
    y *= 180.0 / np.pi
    z *= 180.0 / np.pi
    return x, y, z

def getLandmarks(img):
    global faceBBoxDetector
    global landmarksPredictor

    def shapeToLandmarks(shape):
        landmarks = np.zeros((2, 68), dtype=np.uint32)
        for i in range(68):
            landmarks[0, i], landmarks[1, i] = shape.part(i).x, shape.part(i).y
        return landmarks

    rects = faceBBoxDetector(img, 0)
    if len(rects) == 0:
        return False, None

    shape = landmarksPredictor(img, rects[0])
    return True, shapeToLandmarks(shape)

def plotLandmarks(img, landmarks):
    for (x, y) in landmarks.transpose():
        cv2.circle(img, (x, y), 3, (0, 0, 255), -1)

def plotTextonImg(img, text):
    cv2.putText(img, text, (15, 15), cv2.FONT_HERSHEY_PLAIN, 1, (0, 255, 0), 1)

def detect_result(frame):
    global faceBBoxDetector, landmarksPredictor, known_face_encodings, known_face_names

    cameraMat = getCameraMatrix(frame.shape)
    distCoeffs = np.zeros((4, 1))
    success, landmarks = getLandmarks(frame)
    if not success:
        plotTextonImg(frame, 'Face not detected.')
        print("Face not detected")
        return frame

    landmarks2d = landmarks[:, landmarks2dIdx]
    plotLandmarks(frame, landmarks2d)
    landmarks2d = landmarks2d.astype(np.float64)
    success, rotationVec, translationVec = cv2.solvePnP(
        landmarks3d, landmarks2d.T, cameraMat, distCoeffs, flags=cv2.SOLVEPNP_ITERATIVE)
    rotationMat = cv2.Rodrigues(rotationVec)[0]
    pitch, yaw, roll = rotationMatrixToEulerAngles(rotationMat)
    plotTextonImg(frame, f"Pitch:{pitch:.2f}, Yaw:{yaw:.2f}, Roll:{roll:.2f}")

    if yaw > 30:
        print('please dont turn Right')
        winsound.Beep(400,700)
    if yaw < -30:
        print('please dont turn left')
        winsound.Beep(400,700)

    small_frame = cv2.resize(frame, None, fx=0.25, fy=0.25)
    rgb_small_frame = small_frame[:, :, ::-1]

    face_locations = face_recognition.face_locations(rgb_small_frame)
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

    face_names = []
    for encoding in face_encodings:
        matches = face_recognition.compare_faces(known_face_encodings, encoding)
        name = "Unknown"
        if True in matches:
            name = known_face_names[matches.index(True)]
        else:
            print("Unknown person detected")
            winsound.Beep(400,700)
        face_names.append(name)

    for (top, right, bottom, left), name in zip(face_locations, face_names):
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom),
                      (0, 0, 255), cv2.FILLED)
        cv2.putText(frame, name, (left + 6, bottom - 6),
                    cv2.FONT_HERSHEY_DUPLEX, 1, (255, 255, 255), 1)

    (H, W) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (416, 416), swapRB=True, crop=False)
    net.setInput(blob)
    outputs = net.forward(ln)

    boxes, confidences, classIDs = [], [], []

    for out in outputs:
        for detection in out:
            scores = detection[5:]
            classID = np.argmax(scores)
            conf = scores[classID]

            if conf > 0.5:
                box = detection[0:4] * np.array([W, H, W, H])
                (cx, cy, w, h) = box.astype("int")
                x = int(cx - w/2)
                y = int(cy - h/2)

                boxes.append([x,y,int(w),int(h)])
                confidences.append(float(conf))
                classIDs.append(classID)

    idxs = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.3)

    if len(idxs) > 0:
        for i in idxs.flatten():
            x,y,w,h = boxes[i]
            if LABELS[classIDs[i]] == "laptop":
                print("laptop Detected")
                winsound.Beep(400,700)
                cv2.rectangle(frame, (x,y),(x+w,y+h),
                              [int(c) for c in COLORS[classIDs[i]]], 2)
                cv2.putText(frame, "laptop", (x, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0,255,0), 2)

    return frame

@app.route('/')
def index():
    return render_template('index.html')

def generate():
    while True:
        success, frame = vs.read()
        if not success:
            break

        frame = detect_result(frame)
        _, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' +
               buffer.tobytes() + b'\r\n')

@app.route('/video_feed')
def video_feed():

    
    if not vs.isOpened():
        return "Camera not started"

    return Response(generate(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start')
def start():
    global vs
    if not vs.isOpened():
        vs.open(0)
    print("VIDEO STARTED")
    return redirect(url_for('index'))

@app.route('/stop')
def stop():
    global vs
    if vs.isOpened():
        vs.release()
    print("VIDEO STOPPED")
    return redirect(url_for('index'))


@app.route('/logs')
def stream_logs():
    def generate_logs():
        while True:
            msg = log_queue.get()
            yield msg
    return Response(generate_logs(), mimetype='text/plain')


@app.route('/logs_json')
def logs_json():
    logs_list = list(log_queue.queue)
    return jsonify({"logs": logs_list})

if __name__ == '__main__':
    app.run()
