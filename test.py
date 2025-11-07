import cv2

img = cv2.imread('images/dinosaur/viff.020.ppm')
cv2.imshow('PPM Image', img)
cv2.waitKey(0)
cv2.destroyAllWindows()
