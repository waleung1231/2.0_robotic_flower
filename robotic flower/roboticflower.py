import xarm
import cv2
import time

arm = xarm.Controller('USB')

smile_threshold = 10

# Load Haar Cascade classifiers
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')

# Initialize the webcam
cap = cv2.VideoCapture(0)

# Current positions
a = 800
b = -90.25
c = 51.49999999999999
d = -81.75
e = 19.749999999999993

# Target positions (will be updated based on smile detection)
target_a = 800
target_b = -90.25
target_c = 51.49
target_d = -81.75
target_e = 8.25

# Smoothing parameters - smaller values = smoother but slower movement
SMOOTHING_FACTOR = 0.15  # How much to move toward target each iteration (0.0-1.0)

# Smile detection smoothing to prevent jittery movements
SMILE_SMOOTHING = 0.3  # How quickly smile detection adapts (0.0-1.0)
SMILE_THRESHOLD = 0.5  # Confidence threshold to trigger state change (0.0-1.0)
smile_confidence = 0.5  # Start neutral (0.0 = not smiling, 1.0 = smiling)

arm.setPosition([[1,800],[2,-90.25],[3,51.49],[4,-81.75],[5,8.25]], wait=True)

def smooth_move_to_target(current, target, smoothing=SMOOTHING_FACTOR):
    """Smoothly interpolate from current position to target position"""
    return current + (target - current) * smoothing

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(30, 30))

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]

        smiles = smile_cascade.detectMultiScale(roi_gray, scaleFactor=1.8, minNeighbors=20, minSize=(25, 25))

        # Update smile confidence with exponential moving average
        # This smooths out rapid detection changes
        if type(smiles) is tuple:
            # No smile detected - move confidence toward 0.0
            smile_confidence = smile_confidence * (1 - SMILE_SMOOTHING) + 0.0 * SMILE_SMOOTHING
        else:
            # Smile detected - move confidence toward 1.0
            smile_confidence = smile_confidence * (1 - SMILE_SMOOTHING) + 1.0 * SMILE_SMOOTHING

        # Set target positions based on smoothed smile confidence
        if smile_confidence < SMILE_THRESHOLD:
            # Not smiling - set targets to "closed" position
            target_a = 800
            target_c = 51.49
            target_d = -81.75
            target_e = 25.75
            rect_color = (0, 0, 255)  # Red when not smiling
        else:
            # Smiling - set targets to "open" position
            target_a = 200
            target_c = -2.75
            target_d = 2.25
            target_e = 8.25
            rect_color = (0, 255, 0)  # Green when smiling

        # Smoothly interpolate current positions toward target positions
        a = smooth_move_to_target(a, target_a)
        c = smooth_move_to_target(c, target_c)
        d = smooth_move_to_target(d, target_d)
        e = smooth_move_to_target(e, target_e)

        # Update arm position with smoothed values
        arm.setPosition([[1, a], [2, b], [3, c], [4, d], [5, e]], wait=False)

        cv2.rectangle(frame, (x, y), (x+w, y+h), rect_color, 2)

    cv2.imshow('Smile Recognition', frame)

    # Reduced sleep time for smoother, more frequent updates (~30 fps)
    time.sleep(0.03)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

