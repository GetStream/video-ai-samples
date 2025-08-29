import cv2
import math

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from mediapipe.python._framework_bindings import image
from mediapipe.python._framework_bindings import image_frame

Image = image.Image
ImageFormat = image_frame.ImageFormat

DESIRED_HEIGHT = 480
DESIRED_WIDTH = 480

# Performs resizing and showing the image
def resize(image):
  h, w = image.shape[:2]
  if h < w:
    img = cv2.resize(image, (DESIRED_WIDTH, math.floor(h/(w/DESIRED_WIDTH))))
  else:
    img = cv2.resize(image, (math.floor(w/(h/DESIRED_HEIGHT)), DESIRED_HEIGHT))
  return img

class VideoStylizer:
    def __init__(self):
        base_options = python.BaseOptions(model_asset_path='color_sketch.task')
        options = vision.FaceStylizerOptions(base_options=base_options)
        self.stylizer = vision.FaceStylizer.create_from_options(options)

    def stylize(self, frame):
        frame = resize(frame)
        stylized_image = self.stylizer.stylize(Image(image_format=ImageFormat.SRGB, data=frame))
        return stylized_image.numpy_view()
