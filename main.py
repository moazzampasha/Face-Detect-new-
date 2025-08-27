import cv2
from ultralytics import YOLO
import numpy as np
from datetime import datetime
import time
import os
import random
import string

model = YOLO("yolov8s.pt")
model.fuse()

# Create screenshots directory if it doesn't exist
if not os.path.exists("screenshots"):
    os.makedirs("screenshots")

def generate_unique_id():
    """Generate 16-digit random unique ID"""
    return ''.join(random.choices(string.ascii_letters + string.digits, k=16))

def save_screenshot_with_unique_id(frame, unique_id, action, current_time, bbox):
    """Save screenshot with unique ID as filename"""
    # Save full frame with unique ID
    full_filename = f"screenshots/{unique_id}.jpg"
    cv2.imwrite(full_filename, frame)
    
    # Save cropped person image with unique ID
    x1, y1, x2, y2 = bbox
    # Add some padding around the person
    padding = 20
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(frame.shape[1], x2 + padding)
    y2 = min(frame.shape[0], y2 + padding)
    
    cropped_person = frame[y1:y2, x1:x2]
    crop_filename = f"screenshots/{unique_id}_cropped.jpg"
    cv2.imwrite(crop_filename, cropped_person)
    
    print(f"Screenshot saved: {action} - {unique_id}.jpg")

# Camera setup
cap = cv2.VideoCapture(0)  # 0 for default webcam

if not cap.isOpened():
    print("Could not connect to camera.")
    exit()

print("Camera connected successfully. Press 'q' to quit.")

ret, test_frame = cap.read()
if ret:
    frame_height, frame_width = test_frame.shape[:2]
else:
    frame_width, frame_height = 640, 480

# Detection line in the middle of the frame
detection_line_x = frame_width // 2
detection_threshold = 25

# Tracking variables
tracked_objects = {}
next_object_id = 1
frame_count = 0
skip_frames = 1
last_detections = []
max_distance = 300
disappeared_threshold = 200
confidence_threshold = 0.4

# Counters
people_in_count = 0
people_out_count = 0

# Activity logging
activity_log = []

def get_side(center_x):
    """Determine which side of the detection line the person is on"""
    if center_x < detection_line_x - detection_threshold:
        return 'left'
    elif center_x > detection_line_x + detection_threshold:
        return 'right'
    else:
        return 'on_line'

def detect_crossing(object_id, side_history):
    """Detect if person crossed the line and in which direction"""
    if len(side_history) < 2:
        return None
    
    # Check for crossing patterns
    if len(side_history) >= 3:
        # Pattern: left -> on_line -> right (IN)
        if (side_history[-3] == 'left' and 
            side_history[-2] == 'on_line' and 
            side_history[-1] == 'right'):
            return 'in'
        
        # Pattern: right -> on_line -> left (OUT)  
        elif (side_history[-3] == 'right' and 
              side_history[-2] == 'on_line' and 
              side_history[-1] == 'left'):
            return 'out'
    
    # Direct crossing detection
    if len(side_history) >= 2:
        if (side_history[-2] == 'left' and side_history[-1] == 'right'):
            return 'in'
        elif (side_history[-2] == 'right' and side_history[-1] == 'left'):
            return 'out'
    
    return None

def calculate_similarity_score(center1, bbox1, center2, bbox2):
    """Calculate similarity between two detections"""
    # Distance between centers
    distance = ((center1[0] - center2[0]) ** 2 + (center1[1] - center2[1]) ** 2) ** 0.5
    
    # Size similarity
    w1, h1 = bbox1[2] - bbox1[0], bbox1[3] - bbox1[1]
    w2, h2 = bbox2[2] - bbox2[0], bbox2[3] - bbox2[1]
    size_diff = abs(w1 - w2) + abs(h1 - h2)
    
    # Combined score
    score = distance + (size_diff * 0.1)
    return score

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    if frame_count % (skip_frames + 1) != 0:
        detections = last_detections
    else:
        results = model.predict(source=frame, conf=confidence_threshold, classes=[0], verbose=False)
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    
                    # Filter out very small detections
                    box_width = x2 - x1
                    box_height = y2 - y1
                    if box_width < 15 or box_height < 25:
                        continue
                        
                    center_x = int((x1 + x2) / 2)
                    center_y = int((y1 + y2) / 2)
                    detections.append(((center_x, center_y), (x1, y1, x2, y2), conf))
        last_detections = detections

    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Update disappeared frames for all tracked objects
    for oid in tracked_objects:
        tracked_objects[oid]["disappeared_frames"] = tracked_objects[oid].get("disappeared_frames", 0) + 1

    # Match detections to tracked objects
    available_objects = list(tracked_objects.keys())
    object_scores = {}
    for center, box, conf in detections:
        object_scores[center] = {}
        for oid in available_objects:
            compare_center = tracked_objects[oid].get("predicted_center", tracked_objects[oid]["center"])
            prev_bbox = tracked_objects[oid]["bbox"]
            score = calculate_similarity_score(center, box, compare_center, prev_bbox)
            if score < max_distance:
                object_scores[center][oid] = score

    assigned_detections = []
    for center, box, conf in detections:
        best_match = None
        min_score = float('inf')
        if center in object_scores:
            for oid, score in object_scores[center].items():
                if oid in available_objects and score < min_score:
                    best_match = oid
                    min_score = score
        if best_match is not None:
            available_objects.remove(best_match)
            assigned_detections.append((center, box, conf, best_match))
        else:
            assigned_detections.append((center, box, conf, None))

    for center, box, conf, matched_id in assigned_detections:
        current_side = get_side(center[0])
        if matched_id is None:
            matched_id = f"Object_{next_object_id}"
            next_object_id += 1
            
            tracked_objects[matched_id] = {
                "center": center,
                "bbox": box,
                "disappeared_frames": 0,
                "side_history": [current_side],
                "status": "tracking"
            }
        else:
            prev_center = tracked_objects[matched_id]["center"]
            
            # Calculate velocity for prediction
            velocity_x = center[0] - prev_center[0]
            velocity_y = center[1] - prev_center[1]
            
            # Update predicted position
            predicted_x = center[0] + velocity_x
            predicted_y = center[1] + velocity_y
            tracked_objects[matched_id]["predicted_center"] = (predicted_x, predicted_y)
            
            tracked_objects[matched_id]["center"] = center
            tracked_objects[matched_id]["bbox"] = box
            tracked_objects[matched_id]["disappeared_frames"] = 0

            side_history = tracked_objects[matched_id]["side_history"]
            if current_side != 'on_line' and (len(side_history) == 0 or side_history[-1] != current_side):
                side_history.append(current_side)
                if len(side_history) > 8:
                    side_history.pop(0)
            elif current_side == 'on_line' and (len(side_history) == 0 or side_history[-1] != 'on_line'):
                side_history.append(current_side)
                if len(side_history) > 8:
                    side_history.pop(0)

            activity = detect_crossing(matched_id, side_history)
            if activity and tracked_objects[matched_id]["status"] != activity:
                center_x = center[0]
                distance_from_line = abs(center_x - detection_line_x)
                
                # Adaptive distance threshold
                box_width = box[2] - box[0]
                box_height = box[3] - box[1]
                person_size = box_width * box_height
                
                if person_size < 1000:
                    distance_tolerance = 100
                elif person_size < 3000:
                    distance_tolerance = 80
                else:
                    distance_tolerance = 60
                
                if distance_from_line <= distance_tolerance:
                    tracked_objects[matched_id]["status"] = activity
                    
                    # Generate unique ID for this action
                    unique_id = generate_unique_id()
                    
                    if activity == 'in':
                        people_in_count += 1
                        print(f"Person IN | Total IN: {people_in_count}")
                        
                        # Save screenshot and log activity
                        save_screenshot_with_unique_id(frame, unique_id, "IN", current_time, box)
                        activity_log.append(f"{unique_id} IN at {current_time}")
                        
                    elif activity == 'out':
                        people_out_count += 1
                        print(f"Person OUT | Total OUT: {people_out_count}")
                        
                        # Save screenshot and log activity
                        save_screenshot_with_unique_id(frame, unique_id, "OUT", current_time, box)
                        activity_log.append(f"{unique_id} OUT at {current_time}")

        # Draw bounding box
        x1, y1, x2, y2 = box
        person_status = tracked_objects[matched_id]['status']
        if person_status == 'out':
            color = (0, 0, 255)  # Red for out
        elif person_status == 'in':
            color = (0, 255, 0)  # Green for in
        else:  # tracking
            color = (255, 0, 0)  # Blue for tracking

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Remove lost objects
    if frame_count % 90 == 0:
        to_remove = [oid for oid, data in tracked_objects.items() if data["disappeared_frames"] >= disappeared_threshold]
        for oid in to_remove:
            del tracked_objects[oid]

    # Draw the detection line (thin)
    cv2.line(frame, (detection_line_x, 0), (detection_line_x, frame_height), (255, 255, 255), 1)

    # Display simple IN/OUT counters at top left
    cv2.putText(frame, f"IN: {people_in_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"OUT: {people_out_count}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Resize frame for display
    display_width = 800
    display_height = int(frame_height * (display_width / frame_width))
    resized_frame = cv2.resize(frame, (display_width, display_height))

    cv2.imshow("Person Counter", resized_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Save activity report
with open("activity_report.txt", "w", encoding='utf-8') as f:
    f.write("=" * 60 + "\n")
    f.write("        PERSON ACTIVITY REPORT\n")
    f.write("=" * 60 + "\n")
    f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Session Duration: {frame_count} frames processed\n\n")
    
    f.write("=" * 40 + "\n")
    f.write("        SUMMARY STATISTICS\n")
    f.write("=" * 40 + "\n")
    f.write(f"Total People Entered: {people_in_count}\n")
    f.write(f"Total People Exited: {people_out_count}\n")
    f.write(f"Net People Inside: {people_in_count - people_out_count}\n\n")
    
    f.write("=" * 40 + "\n")
    f.write("        ACTIVITY TIMELINE\n")
    f.write("=" * 40 + "\n")
    if activity_log:
        for i, log in enumerate(activity_log, 1):
            f.write(f"{i:3d}. {log}\n")
    else:
        f.write("No entry/exit activities recorded.\n")
    
    f.write("\n" + "=" * 60 + "\n")
    f.write("                    END OF REPORT\n")
    f.write("=" * 60 + "\n")

print(f"\nSession Summary:")
print(f"   • People Entered: {people_in_count}")
print(f"   • People Exited: {people_out_count}")
print(f"   • Net Inside: {people_in_count - people_out_count}")
print(f"   • Activity report saved to: activity_report.txt")

cap.release()
cv2.destroyAllWindows()
