import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import math
import time
import os
import sys


# ============================================================
# SETTINGS
# ============================================================

CAMERA_INDEX = 0

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

WINDOW_WIDTH = 1100
WINDOW_HEIGHT = 620

MODEL_PATH = "hand_landmarker.task"

# Cursor control zone
CONTROL_LEFT = 0.12
CONTROL_RIGHT = 0.88
CONTROL_TOP = 0.10
CONTROL_BOTTOM = 0.82

# Cursor smoothing
SMOOTHING = 5

# Gesture thresholds
CLICK_PINCH_THRESHOLD = 0.055
CLICK_RELEASE_THRESHOLD = 0.085

SCROLL_PINCH_THRESHOLD = 0.055
SCROLL_RELEASE_THRESHOLD = 0.090

# How far you must move before scrolling starts
SCROLL_DEADZONE = 0.025

# Maximum scrolling speed
MAX_SCROLL_SPEED = 6

# Delay between continuous scroll commands
SCROLL_INTERVAL = 0.035


# ============================================================
# CHECK MODEL
# ============================================================

if not os.path.exists(MODEL_PATH):
    print("Missing hand_landmarker.task")
    exit()


# ============================================================
# PYAUTOGUI
# ============================================================

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0

screen_width, screen_height = pyautogui.size()


# ============================================================
# MEDIAPIPE
# ============================================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

landmarker = HandLandmarker.create_from_options(options)


# ============================================================
# CAMERA
# ============================================================

if sys.platform == "darwin":
    CAMERA_BACKEND = cv2.CAP_AVFOUNDATION
elif sys.platform == "win32":
    CAMERA_BACKEND = cv2.CAP_DSHOW
else:
    CAMERA_BACKEND = cv2.CAP_ANY

cap = cv2.VideoCapture(
    CAMERA_INDEX,
    CAMERA_BACKEND
)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

if not cap.isOpened():
    print("Could not open camera.")
    exit()

WINDOW_NAME = "Hand Control"

cv2.namedWindow(
    WINDOW_NAME,
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    WINDOW_NAME,
    WINDOW_WIDTH,
    WINDOW_HEIGHT
)


# ============================================================
# VARIABLES
# ============================================================

previous_x = screen_width / 2
previous_y = screen_height / 2

click_held = False

scroll_mode = False
scroll_anchor_y = None
last_scroll_time = 0


# ============================================================
# FUNCTIONS
# ============================================================

def distance(a, b):
    return math.sqrt(
        (a.x - b.x) ** 2
        +
        (a.y - b.y) ** 2
    )


def clamp(value, minimum, maximum):
    return max(
        minimum,
        min(maximum, value)
    )


def map_cursor(x, y):

    x = clamp(
        x,
        CONTROL_LEFT,
        CONTROL_RIGHT
    )

    y = clamp(
        y,
        CONTROL_TOP,
        CONTROL_BOTTOM
    )

    screen_x = np.interp(
        x,
        [CONTROL_LEFT, CONTROL_RIGHT],
        [0, screen_width - 1]
    )

    screen_y = np.interp(
        y,
        [CONTROL_TOP, CONTROL_BOTTOM],
        [0, screen_height - 1]
    )

    return screen_x, screen_y


# ============================================================
# START INFO
# ============================================================

print()
print("HAND CONTROL")
print("-------------------------")
print("Index finger = move")
print("Thumb + index = click")
print("Thumb + middle = scroll")
print("Q = quit")
print()


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    success, frame = cap.read()

    if not success:
        break


    # Mirror image
    frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape


    # ========================================================
    # MEDIAPIPE
    # ========================================================

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    timestamp_ms = int(
        time.monotonic() * 1000
    )

    result = landmarker.detect_for_video(
        mp_image,
        timestamp_ms
    )


    mode_text = "NO HAND"


    # ========================================================
    # CONTROL AREA
    # ========================================================

    x1 = int(CONTROL_LEFT * w)
    x2 = int(CONTROL_RIGHT * w)

    y1 = int(CONTROL_TOP * h)
    y2 = int(CONTROL_BOTTOM * h)

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (255, 255, 255),
        2
    )


    # ========================================================
    # HAND
    # ========================================================

    if result.hand_landmarks:

        landmarks = result.hand_landmarks[0]

        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        middle_tip = landmarks[12]

        index_pip = landmarks[6]
        middle_pip = landmarks[10]
        ring_pip = landmarks[14]
        pinky_pip = landmarks[18]

        ring_tip = landmarks[16]
        pinky_tip = landmarks[20]


        # ----------------------------------------------------
        # Finger states
        # ----------------------------------------------------

        index_up = index_tip.y < index_pip.y

        middle_up = middle_tip.y < middle_pip.y

        ring_up = ring_tip.y < ring_pip.y

        pinky_up = pinky_tip.y < pinky_pip.y


        # ----------------------------------------------------
        # Pinch distances
        # ----------------------------------------------------

        index_pinch = distance(
            thumb_tip,
            index_tip
        )

        middle_pinch = distance(
            thumb_tip,
            middle_tip
        )


        # ====================================================
        # ENTER SCROLL MODE
        # ====================================================

        if not scroll_mode:

            if (
                middle_pinch < SCROLL_PINCH_THRESHOLD
                and middle_pinch < index_pinch
            ):

                scroll_mode = True

                # Position where scroll started becomes neutral point
                scroll_anchor_y = (
                    thumb_tip.y + middle_tip.y
                ) / 2

                last_scroll_time = time.time()


        # ====================================================
        # SCROLL MODE
        # ====================================================

        if scroll_mode:

            click_held = False

            current_scroll_y = (
                thumb_tip.y + middle_tip.y
            ) / 2


            # ------------------------------------------------
            # RELEASE SCROLL GESTURE
            # ------------------------------------------------

            if middle_pinch > SCROLL_RELEASE_THRESHOLD:

                scroll_mode = False
                scroll_anchor_y = None

                mode_text = "READY"


            else:

                # Difference from position where scroll began
                delta = current_scroll_y - scroll_anchor_y


                # =================================================
                # NEUTRAL ZONE
                # =================================================

                if abs(delta) < SCROLL_DEADZONE:

                    mode_text = "SCROLL STOP"


                # =================================================
                # HAND ABOVE START POSITION
                # = SCROLL UP
                # =================================================

                elif delta < -SCROLL_DEADZONE:

                    mode_text = "SCROLL UP"

                    # Calculate speed based on hand distance
                    intensity = abs(delta) - SCROLL_DEADZONE

                    speed = int(
                        np.interp(
                            intensity,
                            [0, 0.20],
                            [1, MAX_SCROLL_SPEED]
                        )
                    )

                    speed = int(
                        clamp(
                            speed,
                            1,
                            MAX_SCROLL_SPEED
                        )
                    )


                    current_time = time.time()

                    if (
                        current_time - last_scroll_time
                        >= SCROLL_INTERVAL
                    ):

                        pyautogui.scroll(speed)

                        last_scroll_time = current_time


                # =================================================
                # HAND BELOW START POSITION
                # = SCROLL DOWN
                # =================================================

                elif delta > SCROLL_DEADZONE:

                    mode_text = "SCROLL DOWN"

                    intensity = delta - SCROLL_DEADZONE

                    speed = int(
                        np.interp(
                            intensity,
                            [0, 0.20],
                            [1, MAX_SCROLL_SPEED]
                        )
                    )

                    speed = int(
                        clamp(
                            speed,
                            1,
                            MAX_SCROLL_SPEED
                        )
                    )


                    current_time = time.time()

                    if (
                        current_time - last_scroll_time
                        >= SCROLL_INTERVAL
                    ):

                        pyautogui.scroll(-speed)

                        last_scroll_time = current_time


        # ====================================================
        # NORMAL MODE
        # ====================================================

        else:

            previous_scroll_y = None


            # ------------------------------------------------
            # CLICK
            # ------------------------------------------------

            if index_pinch < CLICK_PINCH_THRESHOLD:

                mode_text = "CLICK"

                if not click_held:

                    try:
                        pyautogui.click()

                    except pyautogui.FailSafeException:
                        break

                    click_held = True


            # Release click
            elif index_pinch > CLICK_RELEASE_THRESHOLD:

                click_held = False


                # --------------------------------------------
                # MOVE
                # --------------------------------------------

                if index_up:

                    mode_text = "MOVE"

                    target_x, target_y = map_cursor(
                        index_tip.x,
                        index_tip.y
                    )


                    current_x = (
                        previous_x
                        +
                        (
                            target_x
                            - previous_x
                        )
                        / SMOOTHING
                    )

                    current_y = (
                        previous_y
                        +
                        (
                            target_y
                            - previous_y
                        )
                        / SMOOTHING
                    )


                    try:

                        pyautogui.moveTo(
                            current_x,
                            current_y,
                            duration=0
                        )

                    except pyautogui.FailSafeException:
                        break


                    previous_x = current_x
                    previous_y = current_y


                else:

                    mode_text = "READY"


        # ====================================================
        # DRAW HAND
        # ====================================================

        points = []

        for landmark in landmarks:

            px = int(
                landmark.x * w
            )

            py = int(
                landmark.y * h
            )

            points.append(
                (px, py)
            )

            cv2.circle(
                frame,
                (px, py),
                5,
                (0, 255, 0),
                -1
            )


        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),

            (0, 5), (5, 6), (6, 7), (7, 8),

            (5, 9), (9, 10), (10, 11), (11, 12),

            (9, 13), (13, 14), (14, 15), (15, 16),

            (13, 17), (17, 18), (18, 19), (19, 20),

            (0, 17)
        ]


        for a, b in connections:

            cv2.line(
                frame,
                points[a],
                points[b],
                (255, 255, 255),
                2
            )


        # Index highlight
        cv2.circle(
            frame,
            points[8],
            12,
            (0, 0, 255),
            2
        )


    else:

        scroll_mode = False
        previous_scroll_y = None
        click_held = False


    # ========================================================
    # UI
    # ========================================================

    cv2.rectangle(
        frame,
        (15, 15),
        (260, 75),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        frame,
        f"MODE: {mode_text}",
        (30, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2
    )


    cv2.imshow(
        WINDOW_NAME,
        frame
    )


    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()
landmarker.close()
cv2.destroyAllWindows()

print("Hand control stopped.")