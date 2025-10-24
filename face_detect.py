import cv2

# 读取图片
img = cv2.imread("face.jpg")

# 检查图片是否读取成功
if img is None:
    print("❌ 无法读取图片，请确认 face.jpg 与本程序在同一文件夹内。")
    exit()

# 加载 OpenCV 自带的人脸识别模型
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# 将图片转为灰度图
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 进行人脸检测
faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))

# 打印检测到的人脸数量
print(f"检测到 {len(faces)} 张人脸")

# 在检测到的人脸区域画出绿色矩形框
for (x, y, w, h) in faces:
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

# 显示结果
cv2.imshow("Face Detection Result", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
