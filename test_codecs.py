import cv2
import os

codecs = ['avc1', 'mp4v', 'XVID', 'MJPG', 'DIVX', 'WMV2', 'H264']
for c in codecs:
    out = cv2.VideoWriter('test_out.avi', cv2.VideoWriter_fourcc(*c), 25, (640, 480))
    status = 'OK' if out.isOpened() else 'FAIL'
    print(f'{c}: {status}')
    out.release()

if os.path.exists('test_out.avi'):
    os.remove('test_out.avi')
