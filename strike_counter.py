import cv2
import mediapipe as mp
import numpy as np

# --- Initialization ---

# Initialize MediaPipe Pose solution. This object will do the heavy lifting of detecting the person.
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Initialize MediaPipe DrawingUtils. This will help us draw the skeleton on the person.
mp_drawing = mp.solutions.drawing_utils

# --- Configuration ---

# IMPORTANT: Change this to the actual path of your video file.
video_path = 'your_video.mov' 
cap = cv2.VideoCapture(video_path)

# --- State Variables ---

# Counters for left and right hand strikes
left_jab_counter = 0
right_cross_counter = 0

# State machines for each arm to prevent double counting
left_fist_retracted = True 
right_fist_retracted = True

# --- Helper Function ---

def calculate_angle(a, b, c):
    """
    Calculates the interior angle of the vertex 'b'.
    
    Args:
        a: A 2D point (e.g., shoulder).
        b: A 2D point (e.g., elbow, the vertex).
        c: A 2D point (e.g., wrist).
        
    Returns:
        The angle in degrees (from 0 to 180).
    """
    # Convert points to numpy arrays for vector operations
    a = np.array(a) 
    b = np.array(b)
    c = np.array(c)
    
    # Calculate the angles of the vectors (b->a) and (b->c)
    # and find the difference to get the angle between them.
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    
    # Ensure we get the interior angle (less than 180 degrees)
    if angle > 180.0:
        angle = 360 - angle
        
    return angle

# --- Main Loop ---

# Loop through each frame of the video.
while cap.isOpened():
    # Read a frame from the video file.
    ret, frame = cap.read()
    if not ret:
        # If no frame is returned, we've reached the end of the video.
        break

    # --- Pose Detection ---
    
    # Recolor the image to RGB, as MediaPipe expects RGB format.
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False # Make the image non-writeable to pass by reference, improving performance.
  
    # Make the actual pose detection.
    results = pose.process(image)
  
    # Recolor back to BGR for rendering with OpenCV.
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # --- Strike Counting Logic ---
    
    # Use a try-except block to handle frames where no person is detected.
    try:
        landmarks = results.pose_landmarks.landmark
        
        # --- Get All Necessary Coordinates ---
        left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
        right_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
        left_elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x, landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
        right_elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]
        left_wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x, landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
        right_wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]
        left_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x, landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
        right_hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]
        left_knee = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x, landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y]
        right_knee = [landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y]
        left_ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x, landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]
        right_ankle = [landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]
        
        # --- LEFT JAB LOGIC ---
        left_elbow_angle = calculate_angle(left_shoulder, left_elbow, left_wrist)
        
        # Condition 1: Arm is extended straight.
        left_arm_extended = left_elbow_angle > 160
        # Condition 2: Wrist is at a reasonable height for a punch (Y is smaller when higher).
        left_punch_at_correct_height = left_wrist[1] < left_shoulder[1] + 0.1
        # Condition 3: Check for a high kick (ankle higher than opposite hip).
        is_kicking = right_knee[1] < right_hip[1] 

        # Check if shoulders are relatively level
        shoulder_y_difference = abs(left_shoulder[1] - right_shoulder[1])
        are_shoulders_level = shoulder_y_difference < 0.08 # True if shoulders are mostly level
        
        if left_arm_extended and left_punch_at_correct_height and not is_kicking and left_fist_retracted and are_shoulders_level:
            left_jab_counter += 1
            left_fist_retracted = False
        if left_elbow_angle < 90:
            left_fist_retracted = True

        # --- RIGHT CROSS LOGIC ---
        right_elbow_angle = calculate_angle(right_shoulder, right_elbow, right_wrist)

        # Condition 1: Arm is extended straight.
        right_arm_extended = right_elbow_angle > 160
        # Condition 2: Wrist is at a reasonable height for a punch.
        right_punch_at_correct_height = right_wrist[1] < right_shoulder[1] + 0.1

        if right_arm_extended and right_punch_at_correct_height and not is_kicking and right_fist_retracted:
            right_cross_counter += 1
            right_fist_retracted = False
        if right_elbow_angle < 90:
            right_fist_retracted = True

    except:
        # If no landmarks are found, just skip the logic for this frame.
        pass

    # --- Display Output ---
    
    # Draw the pose landmarks (skeleton) on the image.
    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
    
    # Display the jab and cross count on the screen.
    total_strikes = left_jab_counter + right_cross_counter
    cv2.putText(image, f"jabs: {left_jab_counter}", 
                (10, 50), # Position on screen
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2, cv2.LINE_AA)

    # Show the final image in a window.
    cv2.imshow('Muay Thai Strike Counter', image)

    # Allow the user to quit by pressing 'q'.
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

# --- Cleanup ---

# Release the video capture object and close all OpenCV windows.
cap.release()
cv2.destroyAllWindows()

# Print the final count to the console.
print(f"Final Jab Count: {left_jab_counter}")
print(f"Final Cross Count: {right_cross_counter}")
