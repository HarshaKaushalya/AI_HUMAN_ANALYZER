import os
import cv2
import numpy as np

AGE_LIST = ["(0-2)","(4-6)","(8-12)","(15-20)","(25-32)","(38-43)","(48-53)","(60-100)"]
GENDER_LIST = ["Male", "Female"]

class AgeGender:
    def __init__(self, model_dir):
        age_p = os.path.join(model_dir, "age_deploy.prototxt")
        age_m = os.path.join(model_dir, "age_net.caffemodel")
        gen_p = os.path.join(model_dir, "gender_deploy.prototxt")
        gen_m = os.path.join(model_dir, "gender_net.caffemodel")

        self.ok = all(os.path.exists(x) for x in [age_p, age_m, gen_p, gen_m])
        if not self.ok:
            self.age_net = None
            self.gender_net = None
            return

        self.age_net = cv2.dnn.readNetFromCaffe(age_p, age_m)
        self.gender_net = cv2.dnn.readNetFromCaffe(gen_p, gen_m)

    def predict(self, face_bgr):
        if not self.ok:
            return None

        blob = cv2.dnn.blobFromImage(face_bgr, 1.0, (227, 227),
                                     (78.4263377603, 87.7689143744, 114.895847746),
                                     swapRB=False)

        self.gender_net.setInput(blob)
        g = self.gender_net.forward()[0]
        gender = GENDER_LIST[int(np.argmax(g))]

        self.age_net.setInput(blob)
        a = self.age_net.forward()[0]
        age = AGE_LIST[int(np.argmax(a))]

        return {"gender": gender, "age": age}
