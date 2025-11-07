import cv2

def main():
    car_cascade = cv2.CascadeClassifier('cars.xml')
    if car_cascade.empty():
        raise FileNotFoundError("cars.xml not found.")

    cap = cv2.VideoCapture('video.mp4')
    if not cap.isOpened():
        raise FileNotFoundError("video.avi not found or cannot be opened.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cars = car_cascade.detectMultiScale(gray, 1.1, 1)
        for (x, y, w, h) in cars:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.imshow('video', frame)
        if cv2.waitKey(33) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
