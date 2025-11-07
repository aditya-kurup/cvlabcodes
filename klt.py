import cv2, numpy as np

cap = cv2.VideoCapture('video.mp4')
ret, old = cap.read()
old_gray = cv2.cvtColor(old, cv2.COLOR_BGR2GRAY)
p0 = cv2.goodFeaturesToTrack(old_gray, 100, 0.3, 7)
if p0 is None: exit("No features found.")

mask = np.zeros_like(old)
while True:
    ret, frame = cap.read()
    if not ret: break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(old_gray, gray, p0, None)
    if p1 is None: break
    for (a,b),(c,d) in zip(p1[st==1], p0[st==1]):
        a,b,c,d = map(int,[a,b,c,d])
        mask = cv2.line(mask,(a,b),(c,d),(0,255,0),2)
        frame = cv2.circle(frame,(a,b),3,(0,255,0),-1)
    cv2.imshow('KLT', cv2.add(frame, mask))
    if cv2.waitKey(1)&0xFF==ord('q'): break
    old_gray, p0 = gray, p1[st==1].reshape(-1,1,2)

cap.release()
cv2.destroyAllWindows()
