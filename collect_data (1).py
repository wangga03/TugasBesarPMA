"""
Data Collection Tool - Mouse Support & Direct Jump
"""
import cv2
import numpy as np
import os
from collections import deque
from cvzone.HandTrackingModule import HandDetector

# Config
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
LINE_THICKNESS = 8
SMOOTHING_WINDOW = 5

# Dataset config
DATASET_DIR = "/home/wgg/tubes-pma/3/test"
CLASSES = list("abcdefghijklmnopqrstuvwxyz") + ["space"]

# Global state untuk mouse callback
mouse_state = {
    "drawing": False,
    "last_point": None,
    "canvas": None  # Akan diisi di main
}

current_class_idx = 0
samples_collected = {cls: 0 for cls in CLASSES}

# Count existing samples
for cls in CLASSES:
    cls_dir = os.path.join(DATASET_DIR, cls)
    if os.path.exists(cls_dir):
        samples_collected[cls] = len([f for f in os.listdir(cls_dir) if f.endswith('.png')])
    else:
        os.makedirs(cls_dir, exist_ok=True)


def mouse_callback(event, x, y, flags, param):
    """Handle mouse drawing events"""
    global mouse_state
    
    if mouse_state["canvas"] is None:
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        mouse_state["drawing"] = True
        mouse_state["last_point"] = (x, y)
        
    elif event == cv2.EVENT_MOUSEMOVE:
        if mouse_state["drawing"]:
            current_point = (x, y)
            if mouse_state["last_point"] is not None:
                cv2.line(mouse_state["canvas"], mouse_state["last_point"], current_point, 255, LINE_THICKNESS)
            mouse_state["last_point"] = current_point
            
    elif event == cv2.EVENT_LBUTTONUP:
        mouse_state["drawing"] = False
        mouse_state["last_point"] = None


def detect_index_finger_up(hand):
    """Check if index finger is up"""
    lm = hand['lmList']
    index_up = lm[8][1] < lm[6][1]
    middle_down = lm[12][1] > lm[8][1]
    return index_up and middle_down


def save_canvas(canvas, class_name):
    """Save canvas to dataset"""
    if np.count_nonzero(canvas) < 50:
        return False, "Too few pixels"
    
    cls_dir = os.path.join(DATASET_DIR, class_name)
    os.makedirs(cls_dir, exist_ok=True)
    
    count = len([f for f in os.listdir(cls_dir) if f.endswith('.png')])
    filename = f"{class_name}-{count+1:04d}.png"
    filepath = os.path.join(cls_dir, filename)
    
    rgba = np.zeros((canvas.shape[0], canvas.shape[1], 4), dtype=np.uint8)
    rgba[..., :3] = 255  # White
    rgba[..., 3] = canvas  # Alpha from canvas
    
    cv2.imwrite(filepath, rgba)
    samples_collected[class_name] += 1
    
    return True, filepath


def draw_ui(frame, current_class, message=""):
    """Draw UI"""
    h, w = frame.shape[:2]
    
    # Background
    cv2.rectangle(frame, (0, 0), (w, 120), (0, 0, 0), -1)
    
    # Title
    cv2.putText(frame, "DATA COLLECTION (Mouse + Hand)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    
    # Current class
    cv2.putText(frame, f"Class: {current_class.upper()}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
    
    # Samples count
    cv2.putText(frame, f"Samples: {samples_collected[current_class]}", (10, 105),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    
    # Controls info
    controls = [
        "A-Z: Jump to Class | (-): Space Class",
        "SPACE=Save | C=Clear | Mouse Drag=Draw"
    ]
    
    y_pos = h - 50
    for text in controls:
        cv2.putText(frame, text, (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y_pos += 20
    
    # Message
    if message:
        cv2.rectangle(frame, (w//2-200, h//2-30), (w//2+200, h//2+30), (0, 255, 0), -1)
        cv2.putText(frame, message, (w//2-190, h//2+10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)


def main():
    global current_class_idx, mouse_state
    
    # Init camera
    cap = cv2.VideoCapture(0)
    # Force MJPG for WSL
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    
    ret, frame = cap.read()
    if not ret:
        print("✗ Error: Cannot open camera.")
        return
    
    h, w = frame.shape[:2]
    
    # Initialize Canvas
    mouse_state["canvas"] = np.zeros((h, w), dtype=np.uint8)
    
    # Setup Window & Mouse Callback
    window_name = "Data Collection"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)
    
    detector = HandDetector(detectionCon=0.7, maxHands=1)
    
    point_buffer = deque(maxlen=SMOOTHING_WINDOW)
    prev_point = None
    message = ""
    message_timer = 0
    
    print(f"Starting collection for: {CLASSES[current_class_idx]}")
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        frame = cv2.flip(frame, 1)
        hands, img = detector.findHands(frame, draw=True, flipType=False)
        
        # --- LOGIKA HAND DRAWING ---
        is_hand_drawing = False
        if hands:
            hand = hands[0]
            if detect_index_finger_up(hand):
                lm = hand['lmList']
                x, y = lm[8][0], lm[8][1]
                point_buffer.append((x, y))
                
                if len(point_buffer) >= 2:
                    avg_x = int(np.mean([p[0] for p in point_buffer]))
                    avg_y = int(np.mean([p[1] for p in point_buffer]))
                    current_point = (avg_x, avg_y)
                    
                    if prev_point is not None:
                        # Draw on shared canvas
                        cv2.line(mouse_state["canvas"], prev_point, current_point, 255, LINE_THICKNESS)
                    
                    prev_point = current_point
                    is_hand_drawing = True
                elif len(point_buffer) == 1:
                    prev_point = point_buffer[0]
                    is_hand_drawing = True
                
                cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)
        
        if not is_hand_drawing:
            prev_point = None
            point_buffer.clear()
        
        # --- RENDER CANVAS KE FRAME ---
        canvas = mouse_state["canvas"]
        canvas_bgr = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
        canvas_colored = cv2.applyColorMap(canvas, cv2.COLORMAP_HOT)
        mask = canvas > 0
        
        # Overlay canvas ke frame kamera
        for c in range(3):
            frame[:, :, c] = np.where(mask, 
                                     cv2.addWeighted(frame[:, :, c:c+1], 0.3, 
                                                     canvas_colored[:, :, c:c+1], 0.7, 0).squeeze(),
                                     frame[:, :, c])
        
        # Draw UI
        current_class = CLASSES[current_class_idx]
        draw_ui(frame, current_class, message if message_timer > 0 else "")
        
        cv2.imshow(window_name, frame)
        # cv2.imshow("Canvas Only", canvas) # Opsional jika ingin lihat canvas hitam putih
        
        if message_timer > 0:
            message_timer -= 1
            if message_timer == 0: message = ""
        
        # --- CONTROLS ---
        key = cv2.waitKey(1) & 0xFF
        
        # 1. Standard Controls
        if key == ord('q'):
            break
        elif key == ord('c'):
            # Clear canvas (gunakan [:]=0 agar referensi memori tidak putus untuk mouse callback)
            mouse_state["canvas"][:] = 0 
            message = "Canvas Cleared"
            message_timer = 30
        elif key == ord(' '):
            success, result = save_canvas(mouse_state["canvas"], current_class)
            if success:
                message = f"Saved! Total: {samples_collected[current_class]}"
                print(f"✓ Saved ({current_class}): {result}")
                mouse_state["canvas"][:] = 0
            else:
                message = f"Error: {result}"
            message_timer = 60
            
        # 2. Sequential Class Change
        elif key == ord('['):
            current_class_idx = (current_class_idx - 1) % len(CLASSES)
            message = f"-> {CLASSES[current_class_idx].upper()}"
            message_timer = 20
        elif key == ord(']'):
            current_class_idx = (current_class_idx + 1) % len(CLASSES)
            message = f"-> {CLASSES[current_class_idx].upper()}"
            message_timer = 20
            
        # 3. DIRECT JUMP (A-Z)
        elif ord('a') <= key <= ord('z'):
            char_pressed = chr(key)
            if char_pressed in CLASSES:
                current_class_idx = CLASSES.index(char_pressed)
                message = f"JUMP: {char_pressed.upper()}"
                message_timer = 30
                print(f"Jumped to class: {char_pressed}")
        
        # Jump to SPACE (pakai tombol '-' atau '_')
        elif key == ord('-') or key == ord('_'):
            if "space" in CLASSES:
                current_class_idx = CLASSES.index("space")
                message = "JUMP: SPACE"
                message_timer = 30
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()