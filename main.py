import cv2
import pyautogui
import numpy as np
from hand_tracker import HandTracker
import time


# Disable PyAutoGUI fail-safe
pyautogui.FAILSAFE = False

# Get screen dimensions
screen_width, screen_height = pyautogui.size()


class GestureController:
    """Main controller for hand gesture recognition and action execution."""
    
    def __init__(self):
        """Initialize the gesture controller."""
        # Initialize camera
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # Get actual frame dimensions
        ret, frame = self.cap.read()
        if ret:
            self.frame_height, self.frame_width = frame.shape[:2]
        else:
            self.frame_width, self.frame_height = 640, 480
        
        # Initialize hand tracker
        self.tracker = HandTracker(max_hands=1)
        
        # Light smoothing - Fast response with minimal jitter
        self.smooth_factor = 1.5  # Very light smoothing - fast and responsive
        # Initialize to current mouse position
        current_pos = pyautogui.position()
        self.prev_x, self.prev_y = current_pos[0], current_pos[1]
        
        # Frame margins for better control (use center 80% of frame)
        self.frame_margin = 0.1
        
        # Click detection
        self.click_threshold = 0.08  # Distance threshold for pinch (increased for easier detection)
        self.click_cooldown = 0.3  # Seconds between clicks
        self.last_click_time = 0
        
        # Double click detection
        self.double_click_window = 0.4  # Time window for double click (seconds)
        self.last_single_click_time = 0
        self.click_count = 0
        
        # Drag state
        self.dragging = False
        
        # 3-finger pinch state for double tap
        self.three_finger_pinch_count = 0
        self.last_three_finger_pinch_time = 0
        self.three_finger_cooldown = 0.5  # Time window for 2 pinches
        
    def map_to_screen(self, x, y):
        """
        Map camera coordinates to screen coordinates.
        
        Args:
            x: Normalized x coordinate (0-1)
            y: Normalized y coordinate (0-1)
            
        Returns:
            (screen_x, screen_y) tuple
        """
        # Apply margin and scale to use center portion of frame
        # This gives better control by using only the center 80% of the camera view
        x_scaled = (x - self.frame_margin) / (1 - 2 * self.frame_margin)
        y_scaled = (y - self.frame_margin) / (1 - 2 * self.frame_margin)
        
        # Clamp to 0-1 range
        x_scaled = max(0, min(1, x_scaled))
        y_scaled = max(0, min(1, y_scaled))
        
        # Map to screen (NO flip - direct mapping so finger movement matches cursor)
        screen_x = int(x_scaled * screen_width)
        screen_y = int(y_scaled * screen_height)
        
        # Clamp to screen bounds
        screen_x = max(0, min(screen_width - 1, screen_x))
        screen_y = max(0, min(screen_height - 1, screen_y))
        
        return screen_x, screen_y
    
    def smooth_cursor(self, x, y):
        """
        Apply simple smoothing to cursor movement.
        
        Args:
            x: Target x coordinate
            y: Target y coordinate
            
        Returns:
            (smoothed_x, smoothed_y) tuple
        """
        smooth_x = self.prev_x + (x - self.prev_x) / self.smooth_factor
        smooth_y = self.prev_y + (y - self.prev_y) / self.smooth_factor
        
        self.prev_x, self.prev_y = smooth_x, smooth_y
        
        return int(smooth_x), int(smooth_y)
    
    def process_gestures(self, landmarks, fingers):
        """
        Process hand gestures and execute actions.
        
        Args:
            landmarks: Hand landmarks
            fingers: List of finger states [thumb, index, middle, ring, pinky]
        """
        current_time = time.time()
        
        # Get index finger position
        index_pos = self.tracker.get_finger_position(landmarks, 8)  # Index tip
        
        if not index_pos:
            return
        
        # Map to screen coordinates
        screen_x, screen_y = self.map_to_screen(index_pos[0], index_pos[1])
        
        # Gesture 1: Index finger up -> Move cursor (works during drag too!)
        # Move cursor when ONLY index finger is up, OR when dragging
        if (fingers[1] == 1 and sum(fingers) == 1) or self.dragging:
            smooth_x, smooth_y = self.smooth_cursor(screen_x, screen_y)
            pyautogui.moveTo(smooth_x, smooth_y)
        
        # Gesture 2: Check for 3-finger pinch (requires 2 quick pinches)
        thumb_index_dist = self.tracker.get_distance(landmarks, 4, 8)
        thumb_middle_dist = self.tracker.get_distance(landmarks, 4, 12)
        
        # Check if all three fingers are pinched together
        three_finger_pinch = (thumb_index_dist < self.click_threshold and 
                             thumb_middle_dist < self.click_threshold)
        
        if three_finger_pinch:
            # 3-finger pinch detected
            if current_time - self.last_three_finger_pinch_time > 0.2:  # Debounce
                self.three_finger_pinch_count += 1
                self.last_three_finger_pinch_time = current_time
                print(f"👆 3-Finger Pinch {self.three_finger_pinch_count}/2")
                
                # Check if this is the second pinch
                if self.three_finger_pinch_count >= 2:
                    print("👆👆 Double 3-Finger Pinch - Double Tap!")
                    pyautogui.doubleClick()
                    self.three_finger_pinch_count = 0
                    self.last_click_time = current_time
                    self.last_single_click_time = 0
                    self.dragging = False
        else:
            # Reset 3-finger pinch count if too much time passed
            if current_time - self.last_three_finger_pinch_time > self.three_finger_cooldown:
                if self.three_finger_pinch_count > 0:
                    print("3-Finger pinch timeout - reset")
                self.three_finger_pinch_count = 0
            
            # Not 3-finger pinch - check for 2-finger pinch (Click/Drag)
            is_pinching = thumb_index_dist < self.click_threshold
            
            if is_pinching:
                # Pinching detected
                if not self.dragging:
                    # First time pinching - check if it's a click or start of drag
                    if self.last_single_click_time == 0:
                        # Just started pinching
                        self.last_single_click_time = current_time
                    else:
                        # Already pinching - check duration
                        hold_duration = current_time - self.last_single_click_time
                        
                        if hold_duration > 0.4:
                            # Held for 0.4s - start drag mode
                            print("🎨 DRAG MODE - Hold pinch and move hand")
                            pyautogui.mouseDown()
                            self.dragging = True
                # If already dragging, cursor will keep moving (handled by Gesture 1)
            else:
                # Not pinching - released
                if self.dragging:
                    # Was dragging - release
                    print("✅ Drag released!")
                    pyautogui.mouseUp()
                    self.dragging = False
                    self.last_single_click_time = 0
                    self.last_click_time = current_time
                elif self.last_single_click_time > 0:
                    # Quick pinch and release - it's a click
                    hold_duration = current_time - self.last_single_click_time
                    
                    if hold_duration < 0.3:
                        # Quick pinch - check for double click
                        if current_time - self.last_click_time < self.double_click_window:
                            print("🖱️ Double Click!")
                            pyautogui.doubleClick()
                        else:
                            print("🖱️ Single Click!")
                            pyautogui.click()
                        self.last_click_time = current_time
                    
                    self.last_single_click_time = 0
        
        # Gesture 4: Index + Middle up -> Right Click
        if fingers[1] == 1 and fingers[2] == 1 and fingers[0] == 0:
            if current_time - self.last_click_time > self.click_cooldown:
                pyautogui.rightClick()
                self.last_click_time = current_time
    
    def run(self):
        """Main loop for the gesture controller."""
        print("Hand Gesture Controller Started!")
        print("Gestures:")
        print("  - Index finger up: Move cursor")
        print("  - Quick pinch: Single click")
        print("  - Two quick pinches: Double click")
        print("  - 2x 3-finger pinch (thumb+index+middle): Double Tap")
        print("  - Hold pinch (0.4s) + move hand: DRAG files/draw")
        print("  - Release pinch: Drop/Stop drag")
        print("  - Index + Middle up: Right click")
        print("\nPress 'q' to quit")
        
        while True:
            # Read frame
            ret, frame = self.cap.read()
            if not ret:
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Detect hands
            frame = self.tracker.find_hands(frame, draw=True)
            
            # Get landmarks
            landmarks = self.tracker.get_landmarks()
            
            if landmarks:
                # Get finger states
                fingers = self.tracker.fingers_up(landmarks)
                
                # Process gestures
                self.process_gestures(landmarks, fingers)
                
                # Display finger states
                finger_names = ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky']
                y_offset = 30
                for i, (name, state) in enumerate(zip(finger_names, fingers)):
                    color = (0, 255, 0) if state else (0, 0, 255)
                    cv2.putText(frame, f"{name}: {'UP' if state else 'DOWN'}", 
                               (10, y_offset + i * 25), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                # Show pinch distances
                thumb_index_dist = self.tracker.get_distance(landmarks, 4, 8)
                thumb_middle_dist = self.tracker.get_distance(landmarks, 4, 12)
                dist_color = (0, 255, 0) if thumb_index_dist < self.click_threshold else (0, 0, 255)
                cv2.putText(frame, f"Pinch: {thumb_index_dist:.3f} (Click < {self.click_threshold})", 
                           (10, y_offset + 150), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, dist_color, 2)
                
                # Show 3-finger pinch status
                three_finger_color = (0, 255, 0) if (thumb_index_dist < self.click_threshold and 
                                                      thumb_middle_dist < self.click_threshold) else (255, 255, 255)
                cv2.putText(frame, f"3-Finger: {thumb_middle_dist:.3f} ({self.three_finger_pinch_count}/2)", 
                           (10, y_offset + 175), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, three_finger_color, 2)
                
                # Show finger count
                finger_count = sum(fingers)
                count_color = (0, 255, 0) if finger_count >= 4 else (255, 255, 255)
                cv2.putText(frame, f"Fingers Up: {finger_count}/5", 
                           (10, y_offset + 180), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, count_color, 2)
                
                # Show drag mode
                if self.dragging:
                    cv2.putText(frame, "🎨 DRAGGING - Move hand to drag", 
                               (10, y_offset + 210), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Show frame
            cv2.imshow('Hand Gesture Controller', frame)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    controller = GestureController()
    controller.run()
