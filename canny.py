import cv2

img = cv2.imread('image.jpg', 0)
if img is None:
    raise FileNotFoundError("input.jpg not found.")

blur = cv2.GaussianBlur(img, (5, 5), 0)
sx = cv2.Sobel(blur, cv2.CV_16S, 1, 0)
sy = cv2.Sobel(blur, cv2.CV_16S, 0, 1)
sobel = cv2.bitwise_or(cv2.convertScaleAbs(sx), cv2.convertScaleAbs(sy))
canny = cv2.Canny(blur, 100, 200)

cv2.imshow('Sobel', sobel)
cv2.imshow('Canny', canny)
cv2.waitKey(0)
cv2.destroyAllWindows()
