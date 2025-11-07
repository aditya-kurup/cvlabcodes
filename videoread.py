import cv2
cap = cv2.VideoCapture('video.mp4')
if not cap.isOpened():
    raise FileNotFoundError("video.mp4 not found or cannot be opened.")
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imshow('Video', frame)
    if cv2.waitKey(25) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()