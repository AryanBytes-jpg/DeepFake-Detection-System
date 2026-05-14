import cv2

img = cv2.imread("test.jpg")

img = cv2.resize(img, (300, 300))

cv2.imshow("Resized Image", img)

cv2.waitKey(0)