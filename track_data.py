import cv2
import pandas as pd
import numpy as np
import time

# CONFIGURATION: Update filename and tune HSV ranges if needed
VIDEO_PATH = 'DSC_0500.MOV' 
DEBUG_MODE = True  # Set to False to disable debug windows
# HSV Color Ranges: [Low_H, Low_S, Low_V], [High_H, High_S, High_V]
colors = {
    'cyan':   ([80, 100, 100], [100, 255, 255]),
    'yellow': ([20, 100, 100], [35, 255, 255]),
    'red':    ([170, 100, 100], [180, 255, 255]) # Red wraps 170-180 and 0-10
}

# Color BGR values for drawing
draw_colors = {
    'cyan': (255, 255, 0),
    'yellow': (0, 255, 255),
    'red': (0, 0, 255)
}

cap = cv2.VideoCapture(VIDEO_PATH)
data = []
frame_count = 0
start_time = time.time()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    frame_count += 1
    # Convert to HSV for better color detection
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 # Current time in seconds
    
    frame_data = {'time': timestamp}
    detected_count = 0
    
    # Create debug frame
    if DEBUG_MODE:
        debug_frame = frame.copy()
        combined_mask = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)

    for name, (lower, upper) in colors.items():
        # Create mask and find contours
        mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
        
        if DEBUG_MODE:
            combined_mask = cv2.bitwise_or(combined_mask, mask)
        
        # Determine center of the largest blob
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            M = cv2.moments(c)
            area = cv2.contourArea(c)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                frame_data[f'{name}_x'] = cx
                frame_data[f'{name}_y'] = cy
                detected_count += 1
                
                # Draw on debug frame
                if DEBUG_MODE:
                    cv2.circle(debug_frame, (cx, cy), 10, draw_colors[name], -1)
                    cv2.circle(debug_frame, (cx, cy), 15, draw_colors[name], 2)
                    cv2.putText(debug_frame, name, (cx + 20, cy), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, draw_colors[name], 2)
                    cv2.putText(debug_frame, f"Area: {int(area)}", (cx + 20, cy + 20), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, draw_colors[name], 1)

    # Display debug information
    if DEBUG_MODE:
        elapsed = time.time() - start_time
        fps = frame_count / elapsed if elapsed > 0 else 0
        
        # Add performance overlay
        cv2.putText(debug_frame, f"Frame: {frame_count} | FPS: {fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(debug_frame, f"Time: {timestamp:.2f}s | Detected: {detected_count}/3", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Resize for display (720p height)
        display_height = 720
        scale = display_height / debug_frame.shape[0]
        display_width = int(debug_frame.shape[1] * scale)
        debug_resized = cv2.resize(debug_frame, (display_width, display_height))
        mask_resized = cv2.resize(combined_mask, (display_width, display_height))
        
        # Show frames
        cv2.imshow('Tracking Debug', debug_resized)
        cv2.imshow('Combined Mask', mask_resized)
        
        # Press 'q' to quit early
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print(f"\nStopped early at frame {frame_count}")
            break

    data.append(frame_data)

cap.release()
if DEBUG_MODE:
    cv2.destroyAllWindows()

# Calculate and display statistics
elapsed = time.time() - start_time
df = pd.DataFrame(data)
df.to_csv('tracking_data.csv', index=False)

print(f"\n=== Tracking Complete ===")
print(f"Total frames processed: {len(df)}")
print(f"Total time: {elapsed:.2f} seconds")
print(f"Average FPS: {len(df)/elapsed:.2f}")
print(f"\nDetection Statistics:")
for color in colors.keys():
    detected = df[f'{color}_x'].notna().sum()
    print(f"  {color.capitalize()}: {detected}/{len(df)} frames ({100*detected/len(df):.1f}%)")
print(f"\nData saved to tracking_data.csv")