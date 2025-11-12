import numpy as np
import cv2

# Webcam setup
webcam = cv2.VideoCapture(0)

# Adjusted HSV ranges for darker shades and reduced false positives (high S_min, lower V_min)
# Pure bright RED (ignore dull red or skin)
red_lower1 = np.array([0, 180, 180], np.uint8)
red_upper1 = np.array([10, 255, 255], np.uint8)
red_lower2 = np.array([170, 180, 180], np.uint8)
red_upper2 = np.array([180, 255, 255], np.uint8)

green_lower = np.array([40, 120, 60], np.uint8)
green_upper = np.array([80, 255, 255], np.uint8)

yellow_lower = np.array([20, 120, 60], np.uint8)
yellow_upper = np.array([40, 255, 255], np.uint8)

kernel = np.ones((5, 5), "uint8")

while True:
    _, imageFrame = webcam.read()
    
    # Gaussian blur to reduce noise (helps with darker/variable lighting)
    blurred = cv2.GaussianBlur(imageFrame, (11, 11), 1)
    
    hsvFrame = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    # Red mask (dual for wraparound)
    red_mask1 = cv2.inRange(hsvFrame, red_lower1, red_upper1)
    red_mask2 = cv2.inRange(hsvFrame, red_lower2, red_upper2)
    red_mask = cv2.bitwise_or(red_mask1, red_mask2)

    green_mask = cv2.inRange(hsvFrame, green_lower, green_upper)
    yellow_mask = cv2.inRange(hsvFrame, yellow_lower, yellow_upper)

    # Morphological operations for cleaner edges
    for mask in [red_mask, green_mask, yellow_mask]:
        mask[:] = cv2.dilate(mask, kernel, iterations=1)
        mask[:] = cv2.erode(mask, kernel, iterations=1)

    # Red contours
    contours, _ = cv2.findContours(red_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.contourArea(contour) > 1000:  # Higher to skip small false areas like skin
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(imageFrame, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(imageFrame, "Red", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255))

    # Green contours
    contours, _ = cv2.findContours(green_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.contourArea(contour) > 1000:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(imageFrame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(imageFrame, "Green", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0))

    # Yellow contours
    contours, _ = cv2.findContours(yellow_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.contourArea(contour) > 1000:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(imageFrame, (x, y), (x + w, y + h), (0, 255, 255), 2)
            cv2.putText(imageFrame, "Yellow", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255))

    cv2.imshow("Multiple Color Detection", imageFrame)
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

webcam.release()
cv2.destroyAllWindows()
