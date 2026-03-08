import cv2
import mediapipe as mp
import numpy as np


class HandTracker:
    """Wrapper for MediaPipe Hands to detect and track hand landmarks."""
    
    def __init__(self, max_hands=1, detection_confidence=0.7, tracking_confidence=0.7):
        """
        Initialize the hand tracker.
        
        Args:
            max_hands: Maximum number of hands to detect
            detection_confidence: Minimum confidence for hand detection
            tracking_confidence: Minimum confidence for hand tracking
        """
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence
        )
        
    def find_hands(self, frame, draw=True):
        """
        Detect hands in the frame.
        
        Args:
            frame: BGR image from camera
            draw: Whether to draw landmarks on the frame
            
        Returns:
            Processed frame with landmarks drawn (if draw=True)
        """
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the frame
        self.results = self.hands.process(rgb_frame)
        
        # Draw landmarks if hands detected
        if self.results.multi_hand_landmarks and draw:
            for hand_landmarks in self.results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    frame, 
                    hand_landmarks, 
                    self.mp_hands.HAND_CONNECTIONS
                )
        
        return frame
    
    def get_landmarks(self, hand_no=0):
        """
        Get landmark positions for a specific hand.
        
        Args:
            hand_no: Index of the hand (0 for first hand)
            
        Returns:
            List of landmarks with [id, x, y] or empty list if no hand detected
        """
        landmarks = []
        
        if self.results.multi_hand_landmarks:
            if hand_no < len(self.results.multi_hand_landmarks):
                hand = self.results.multi_hand_landmarks[hand_no]
                
                for id, lm in enumerate(hand.landmark):
                    landmarks.append([id, lm.x, lm.y])
        
        return landmarks
    
    def get_finger_position(self, landmarks, finger_tip_id):
        """
        Get the position of a specific fingertip.
        
        Args:
            landmarks: List of landmarks from get_landmarks()
            finger_tip_id: ID of the fingertip (4=thumb, 8=index, 12=middle, 16=ring, 20=pinky)
            
        Returns:
            (x, y) position or None if not found
        """
        for lm in landmarks:
            if lm[0] == finger_tip_id:
                return (lm[1], lm[2])
        return None
    
    def get_distance(self, landmarks, id1, id2):
        """
        Calculate distance between two landmarks.
        
        Args:
            landmarks: List of landmarks
            id1: First landmark ID
            id2: Second landmark ID
            
        Returns:
            Distance between the two points
        """
        pos1 = None
        pos2 = None
        
        for lm in landmarks:
            if lm[0] == id1:
                pos1 = (lm[1], lm[2])
            if lm[0] == id2:
                pos2 = (lm[1], lm[2])
        
        if pos1 and pos2:
            return np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)
        
        return 0
    
    def fingers_up(self, landmarks):
        """
        Detect which fingers are up.
        
        Args:
            landmarks: List of landmarks
            
        Returns:
            List of 5 values (1=up, 0=down) for [thumb, index, middle, ring, pinky]
        """
        if not landmarks:
            return [0, 0, 0, 0, 0]
        
        fingers = []
        tip_ids = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky
        
        # Convert landmarks to dict for easier access
        lm_dict = {lm[0]: (lm[1], lm[2]) for lm in landmarks}
        
        # Thumb (special case - check distance from palm)
        if 4 in lm_dict and 2 in lm_dict:
            # Check if thumb tip is far from thumb base (extended)
            thumb_dist = np.sqrt((lm_dict[4][0] - lm_dict[2][0])**2 + (lm_dict[4][1] - lm_dict[2][1])**2)
            if thumb_dist > 0.1:  # Threshold for extended thumb
                fingers.append(1)
            else:
                fingers.append(0)
        else:
            fingers.append(0)
        
        # Other fingers (check vertical position)
        for tip_id in tip_ids[1:]:
            pip_id = tip_id - 2  # PIP joint is 2 IDs before tip
            if tip_id in lm_dict and pip_id in lm_dict:
                if lm_dict[tip_id][1] < lm_dict[pip_id][1]:  # Tip above PIP joint
                    fingers.append(1)
                else:
                    fingers.append(0)
            else:
                fingers.append(0)
        
        return fingers
