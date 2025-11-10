import tensorflow as tf
import cv2
import numpy as np
import xarm
import time
import os

# Set display variable for Raspberry Pi
os.environ['DISPLAY'] = ':0'

# Suppress TensorFlow warnings
tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)

try:
    # Load the trained model
    print("Loading model...")
    model = tf.keras.models.load_model('smile_detector.h5')
    print("Model loaded successfully!")

    # Initialize XArm and webcam
    print("Initializing XArm...")
    arm = xarm.Controller('USB')
    print("XArm initialized!")

    print("Initializing camera...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise Exception("Could not open camera")
    print("Camera initialized!")

    # Initialize face detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    if face_cascade.empty():
        raise Exception("Error loading face cascade classifier")
    print("Face detection initialized!")

    # Initial arm positions
    a, b, c, d, e = 800, -90.25, 51.49999999999999, -81.75, 19.749999999999993
    arm.setPosition([[1,800],[2,-90.25],[3,51.49],[4,-81.75],[5,8.25]], wait=True)
    print("Arm positioned to initial position")

    # Target positions for smooth movement
    target_a, target_b, target_c, target_d, target_e = a, b, c, d, e

    # Smoothing parameters - smaller values = smoother but slower movement
    SMOOTHING_FACTOR = 0.15  # How much to move toward target each iteration (0.0-1.0)

    # Smile detection smoothing to prevent jittery movements
    SMILE_SMOOTHING = 0.3  # How quickly smile detection adapts (0.0-1.0)
    SMILE_THRESHOLD = 0.5  # Confidence threshold to trigger state change (0.0-1.0)
    smile_confidence = 0.5  # Start neutral (0.0 = not smiling, 1.0 = smiling)

    def smooth_move_to_target(current, target, smoothing=SMOOTHING_FACTOR):
        """Smoothly interpolate from current position to target position"""
        return current + (target - current) * smoothing

    def predict_smile(face_img):
        """Predict if the face is smiling using our trained model"""
        try:
            # Preprocess the image
            face_img = cv2.resize(face_img, (64, 64))
            face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            face_img = face_img / 255.0
            face_img = face_img.reshape(1, 64, 64, 1)
            
            # Make prediction
            prediction = model.predict(face_img, verbose=0)[0][0]  # Added verbose=0 to suppress progress bar
            return prediction > 0.5
        except Exception as e:
            print(f"Error in smile prediction: {e}")
            return False

    print("Starting main loop. Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            continue
        
        try:
            # Detect faces
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            
            for (x, y, w, h) in faces:
                face_roi = frame[y:y+h, x:x+w]
                is_smiling = predict_smile(face_roi)

                # Update smile confidence with exponential moving average
                # This smooths out rapid detection changes
                if not is_smiling:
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
            
            # Show the frame
            cv2.imshow('Smile Detection', frame)

            # Small delay for smoother, more frequent updates (~30 fps)
            time.sleep(0.03)

        except Exception as e:
            print(f"Error in main loop: {e}")
            continue

        # Check for quit command
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Quit command received")
            break

except Exception as e:
    print(f"Fatal error: {e}")
finally:
    print("Cleaning up...")
    try:
        cap.release()
        cv2.destroyAllWindows()
    except:
        pass
    print("Program terminated")
