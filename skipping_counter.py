import cv2
import mediapipe as mp
import time
import numpy as np

def calculate_visibility(landmark):
    """Helper function to check if a landmark is considered visible."""
    return landmark.visibility > 0.7

def skip_counter_app():
    """
    Main function for the dynamic skip counter application.
    """
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
    mp_drawing = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)

    # --- State and Counter Variables ---
    counter = 0
    stage = 'CALIBRATING'
    
    # --- Calibration Variables ---
    start_time = None
    calibration_duration = 10  # seconds
    hip_y_readings = []
    baseline_hip_y = None
    
    # This threshold is now a multiplier for the jump height relative to the frame.
    # A value of 0.1 means the hips must move up by 10% of the frame's height to count as a jump.
    JUMP_THRESHOLD_MULTIPLIER = 0.1 

    print("Starting Skip Counter App. Press 'q' to quit.")
    print(f"Please stand still in the frame for {calibration_duration} seconds for calibration.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame. Exiting.")
            break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = pose.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        try:
            landmarks = results.pose_landmarks.landmark

            left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
            right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]

            if calculate_visibility(left_hip) and calculate_visibility(right_hip):
                avg_hip_y = (left_hip.y + right_hip.y) / 2

                # --- State Machine Logic ---

                if stage == 'CALIBRATING':
                    if start_time is None:
                        start_time = time.time()
                    
                    elapsed_time = time.time() - start_time
                    
                    if elapsed_time <= calibration_duration:
                        hip_y_readings.append(avg_hip_y)
                        # UI for calibration
                        progress = int((elapsed_time / calibration_duration) * 100)
                        cv2.putText(image, f"CALIBRATING: {progress}%", (15, 60),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
                    else:
                        # Calculate baseline and move to the next stage
                        baseline_hip_y = np.mean(hip_y_readings)
                        stage = 'READY'
                        print(f"Calibration complete. Baseline hip Y: {baseline_hip_y:.2f}")
                        print("Ready to count skips!")
                
                # --- Counting Logic (after calibration) ---
                else:
                    jump_threshold_y = baseline_hip_y - JUMP_THRESHOLD_MULTIPLIER
                    
                    # If hips are above the jump threshold, user is 'UP'
                    if avg_hip_y < jump_threshold_y and stage in ['READY', 'DOWN']:
                        stage = 'UP'
                    
                    # If user was 'UP' and is now below the threshold, they have landed
                    elif avg_hip_y >= jump_threshold_y and stage == 'UP':
                        stage = 'DOWN'
                        counter += 1
                        print(f"Skips: {counter}")

        except Exception:
            # If no person is detected, reset calibration
            start_time = None
            stage = 'CALIBRATING'
            hip_y_readings = []
            pass

        # --- Render UI ---
        cv2.rectangle(image, (0, 0), (300, 40), (245, 117, 16), -1)
        status_text = f'SKIPS: {counter}    STAGE: {stage}'
        cv2.putText(image, status_text, (10, 25), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        
        # Draw pose landmarks
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                                  mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
                                  mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2))
        
        cv2.imshow('Dynamic Skip Counter', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    skip_counter_app()