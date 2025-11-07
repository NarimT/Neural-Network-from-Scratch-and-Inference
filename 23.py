import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np
import test
import joblib
video=cv.VideoCapture(0)
while True:
    rec,frame=video.read()
    frame=cv.resize(frame,(100,100))
    cv.rectangle(frame,(30,30),(58,58),(0,255,0),1)
    img=cv.cvtColor(frame,cv.COLOR_RGB2GRAY)
    img=img[30:58,30:58]
    print(img.shape)
    #print(img)
    img=np.reshape(img,(1,784))
    with open ('digits_model.joblib','rb') as file:
        model=joblib.load(file)
    predict=model.query(img) 
    answer=np.argmax(predict)
    cv.putText(frame,f"{answer}",(20,20),cv.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
    cv.imshow('frame',frame)
    print(f'The network predict: {answer}')
    if cv.waitKey(1)==ord('q'):
        break

video.release()
cv.destroyAllWindows()
        #plt.imshow(frame)
