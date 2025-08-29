import mediapipe as mp
import cv2
import math
import numpy as np
import csv
import time
import logging

# Configure logging
logging.basicConfig(level=logging.ERROR, format='%(asctime)s - %(levelname)s - %(message)s')

# Decorator to measure execution time of functions
def measure_time(func):
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        if end_time - start_time > 0.01:
            logging.debug(f"{func.__name__} executed in {end_time - start_time:.4f} seconds")
        return result
    return wrapper

VISUALIZE_FACE_POINTS = False

filters_config = {
    "anonymous": [
        {
            "path": "filters/anonymous.png",
            "anno_path": "filters/anonymous_annotations.csv",
            "morph": True,
            "animated": False,
            "has_alpha": True,
        }
    ],
}


# Constrains points to be inside boundary
def constrain_point(p, w, h):
    p = (min(max(p[0], 0), w - 1), min(max(p[1], 0), h - 1))
    return p


# Compute similarity transform given two sets of two points.
# OpenCV requires 3 pairs of corresponding points.
# We are faking the third one.
@measure_time
def similarity_transform(inPoints, outPoints):
    s60 = math.sin(60 * math.pi / 180)
    c60 = math.cos(60 * math.pi / 180)

    in_pts = np.copy(inPoints).tolist()
    out_pts = np.copy(outPoints).tolist()

    # The third point is calculated so that the three points make an equilateral triangle
    xin = (
        c60 * (in_pts[0][0] - in_pts[1][0])
        - s60 * (in_pts[0][1] - in_pts[1][1])
        + in_pts[1][0]
    )
    yin = (
        s60 * (in_pts[0][0] - in_pts[1][0])
        + c60 * (in_pts[0][1] - in_pts[1][1])
        + in_pts[1][1]
    )

    in_pts.append([np.int(xin), np.int(yin)])

    xout = (
        c60 * (out_pts[0][0] - out_pts[1][0])
        - s60 * (out_pts[0][1] - out_pts[1][1])
        + out_pts[1][0]
    )
    yout = (
        s60 * (out_pts[0][0] - out_pts[1][0])
        + c60 * (out_pts[0][1] - out_pts[1][1])
        + out_pts[1][1]
    )

    out_pts.append([np.int(xout), np.int(yout)])

    # Now we can use estimateRigidTransform for calculating the similarity transform.
    tform = cv2.estimateAffinePartial2D(np.array([in_pts]), np.array([out_pts]))
    return tform[0]


# Check if a point is inside a rectangle
def rect_contains(rect, point):
    if point[0] < rect[0]:
        return False
    elif point[1] < rect[1]:
        return False
    elif point[0] > rect[2]:
        return False
    elif point[1] > rect[3]:
        return False
    return True


# Calculate Delaunay triangles for set of points
# Returns the vector of indices of 3 points for each triangle
@measure_time
def calculate_delaunay_triangles(rect, points):
    # Create an instance of Subdiv2D
    subdiv = cv2.Subdiv2D(rect)

    # Insert points into subdiv
    for p in points:
        subdiv.insert((int(p[0]), int(p[1])))

    # Get Delaunay triangulation
    triangle_list = subdiv.getTriangleList()

    # Find the indices of triangles in the points array
    delaunay_tri = []

    for t in triangle_list:
        # The triangle returned by getTriangleList is
        # a list of 6 coordinates of the 3 points in
        # x1, y1, x2, y2, x3, y3 format.
        # Store triangle as a list of three points
        pt = [(t[0], t[1]), (t[2], t[3]), (t[4], t[5])]

        if (
            rect_contains(rect, pt[0])
            and rect_contains(rect, pt[1])
            and rect_contains(rect, pt[2])
        ):
            # Variable to store a triangle as indices from list of points
            ind = []
            # Find the index of each vertex in the points list
            for j in range(0, 3):
                for k in range(0, len(points)):
                    if (
                        abs(pt[j][0] - points[k][0]) < 1.0
                        and abs(pt[j][1] - points[k][1]) < 1.0
                    ):
                        ind.append(k)
                # Store triangulation as a list of indices
            if len(ind) == 3:
                delaunay_tri.append((ind[0], ind[1], ind[2]))

    return delaunay_tri


# Apply affine transform calculated using srcTri and dstTri to src and
# output an image of size.
@measure_time
def apply_affine_transform(src, src_tri, dst_tri, size):
    # Given a pair of triangles, find the affine transform.
    warp_mat = cv2.getAffineTransform(np.float32(src_tri), np.float32(dst_tri))

    # Apply the Affine Transform just found to the src image
    dst = cv2.warpAffine(
        src,
        warp_mat,
        (size[0], size[1]),
        None,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    return dst


# Warps and alpha blends triangular regions from img1 and img2 to img
@measure_time
def warp_triangle(img1, img2, t1, t2):
    # Find bounding rectangle for each triangle
    r1 = cv2.boundingRect(np.float32([t1]))
    r2 = cv2.boundingRect(np.float32([t2]))

    # Offset points by left top corner of the respective rectangles
    t1_rect = []
    t2_rect = []
    t2_rect_int = []

    for i in range(0, 3):
        t1_rect.append(((t1[i][0] - r1[0]), (t1[i][1] - r1[1])))
        t2_rect.append(((t2[i][0] - r2[0]), (t2[i][1] - r2[1])))
        t2_rect_int.append(((t2[i][0] - r2[0]), (t2[i][1] - r2[1])))

    # Get mask by filling triangle
    mask = np.zeros((r2[3], r2[2], 3), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.int32(t2_rect_int), (1.0, 1.0, 1.0), 16, 0)

    # Apply warpImage to small rectangular patches
    img1_rect = img1[r1[1] : r1[1] + r1[3], r1[0] : r1[0] + r1[2]]

    size = (r2[2], r2[3])

    img2_rect = apply_affine_transform(img1_rect, t1_rect, t2_rect, size)

    img2_rect = img2_rect * mask

    # Copy triangular region of the rectangular patch to the output image
    img2[r2[1] : r2[1] + r2[3], r2[0] : r2[0] + r2[2]] = img2[
        r2[1] : r2[1] + r2[3], r2[0] : r2[0] + r2[2]
    ] * ((1.0, 1.0, 1.0) - mask)
    img2[r2[1] : r2[1] + r2[3], r2[0] : r2[0] + r2[2]] = (
        img2[r2[1] : r2[1] + r2[3], r2[0] : r2[0] + r2[2]] + img2_rect
    )


# detect facial landmarks in image
@measure_time
def get_landmarks(img):
    mp_face_mesh = mp.solutions.face_mesh
    selected_keypoint_indices = [
        127, 93, 58, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 288, 323, 356, 70, 63, 105, 66, 55,
        285, 296, 334, 293, 300, 168, 6, 195, 4, 64, 60, 94, 290, 439, 33, 160, 158, 173, 153, 144, 398, 385,
        387, 466, 373, 380, 61, 40, 39, 0, 269, 270, 291, 321, 405, 17, 181, 91, 78, 81, 13, 311, 306, 402, 14,
        178, 162, 54, 67, 10, 297, 284, 389
    ]

    height, width = img.shape[:-1]

    with mp_face_mesh.FaceMesh(
        max_num_faces=1, static_image_mode=True, min_detection_confidence=0.5
    ) as face_mesh:
        results = face_mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        if not results.multi_face_landmarks:
            print("Face not detected!!!")
            return 0

        for face_landmarks in results.multi_face_landmarks:
            values = np.array(face_landmarks.landmark)
            face_keypnts = np.zeros((len(values), 2))

            for idx, value in enumerate(values):
                face_keypnts[idx][0] = value.x
                face_keypnts[idx][1] = value.y

            # Convert normalized points to image coordinates
            face_keypnts = face_keypnts * (width, height)
            face_keypnts = face_keypnts.astype("int")

            relevant_keypnts = []

            for i in selected_keypoint_indices:
                relevant_keypnts.append(face_keypnts[i])
            return relevant_keypnts
    return 0


@measure_time
def load_filter_img(img_path, has_alpha):
    # Read the image
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)

    alpha = None
    if has_alpha:
        b, g, r, alpha = cv2.split(img)
        img = cv2.merge((b, g, r))

    return img, alpha


@measure_time
def load_landmarks(annotation_file):
    with open(annotation_file) as csv_file:
        csv_reader = csv.reader(csv_file, delimiter=",")
        points = {}
        for i, row in enumerate(csv_reader):
            # skip head or empty line if it's there
            try:
                x, y = int(row[1]), int(row[2])
                points[row[0]] = (x, y)
            except ValueError:
                continue
        return points


@measure_time
def find_convex_hull(points):
    hull = []
    hull_index = cv2.convexHull(
        np.array(list(points.values())), clockwise=False, returnPoints=False
    )
    add_points = [
        [48], [49], [50], [51], [52], [53], [54], [55], [56], [57], [58], [59],  # Outer lips
        [60], [61], [62], [63], [64], [65], [66], [67],  # Inner lips
        [27], [28], [29], [30], [31], [32], [33], [34], [35],  # Nose
        [36], [37], [38], [39], [40], [41], [42], [43], [44], [45], [46], [47],  # Eyes
        [17], [18], [19], [20], [21], [22], [23], [24], [25], [26]  # Eyebrows
    ]
    hull_index = np.concatenate((hull_index, add_points))
    for i in range(0, len(hull_index)):
        hull.append(points[str(hull_index[i][0])])

    return hull, hull_index


@measure_time
def load_filter(filter_name="anonymous"):
    filters = filters_config[filter_name]

    multi_filter_runtime = []

    for filter in filters:
        temp_dict = {}

        img1, img1_alpha = load_filter_img(filter["path"], filter["has_alpha"])

        temp_dict["img"] = img1
        temp_dict["img_a"] = img1_alpha

        points = load_landmarks(filter["anno_path"])

        temp_dict["points"] = points

        if filter["morph"]:
            # Find convex hull for delaunay triangulation using the landmark points
            hull, hull_index = find_convex_hull(points)

            # Find Delaunay triangulation for convex hull points
            size_img1 = img1.shape
            rect = (0, 0, size_img1[1], size_img1[0])
            dt = calculate_delaunay_triangles(rect, hull)

            temp_dict["hull"] = hull
            temp_dict["hull_index"] = hull_index
            temp_dict["dt"] = dt

            if len(dt) == 0:
                continue

        if filter["animated"]:
            filter_cap = cv2.VideoCapture(filter["path"])
            temp_dict["cap"] = filter_cap

        multi_filter_runtime.append(temp_dict)

    return filters, multi_filter_runtime


class VideoFilter:
    def __init__(self, filter_name="anonymous"):
        self.filters, self.multi_filter_runtime = load_filter(filter_name)
        self.is_first_frame = True
        self.points2_prev = None
        self.img2Gray_prev = None

    @measure_time
    def apply_filter(self, frame):
        points2 = get_landmarks(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        # if face is partially detected
        if not points2 or (len(points2) != 75):
            return frame

        ################ Optical Flow and Stabilization Code #####################
        img2Gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self.is_first_frame:
            self.points2_prev = np.array(points2, np.float32)
            self.img2Gray_prev = np.copy(img2Gray)
            self.is_first_frame = False

        lk_params = dict(
            winSize=(101, 101),
            maxLevel=15,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.001),
        )
        points2_next, st, err = cv2.calcOpticalFlowPyrLK(
            self.img2Gray_prev,
            img2Gray,
            self.points2_prev,
            np.array(points2, np.float32),
            **lk_params,
        )

        # Final landmark points are a weighted average of detected landmarks and tracked landmarks

        for k in range(0, len(points2)):
            d = cv2.norm(np.array(points2[k]) - points2_next[k])
            alpha = math.exp(-d * d / 50)
            points2[k] = (1 - alpha) * np.array(points2[k]) + alpha * points2_next[k]
            points2[k] = constrain_point(points2[k], frame.shape[1], frame.shape[0])
            points2[k] = (int(points2[k][0]), int(points2[k][1]))

        # Update variables for next pass
        self.points2_prev = np.array(points2, np.float32)
        self.img2Gray_prev = img2Gray
        ################ End of Optical Flow and Stabilization Code ###############

        if VISUALIZE_FACE_POINTS:
            for idx, point in enumerate(points2):
                cv2.circle(frame, point, 2, (255, 0, 0), -1)
                cv2.putText(
                    frame,
                    str(idx),
                    point,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.3,
                    (255, 255, 255),
                    1,
                )
            cv2.imshow("landmarks", frame)

        for idx, filter in enumerate(self.filters):
            filter_runtime = self.multi_filter_runtime[idx]
            img1 = filter_runtime["img"]
            points1 = filter_runtime["points"]
            img1_alpha = filter_runtime["img_a"]

            if filter["morph"]:
                hull_index = filter_runtime["hull_index"]
                dt = filter_runtime["dt"]
                hull1 = filter_runtime["hull"]

                # create copy of frame
                warped_img = np.copy(frame)

                # Find convex hull
                hull2 = []
                for i in range(0, len(hull_index)):
                    hull2.append(points2[hull_index[i][0]])

                mask1 = np.zeros(
                    (warped_img.shape[0], warped_img.shape[1]), dtype=np.float32
                )
                mask1 = cv2.merge((mask1, mask1, mask1))
                img1_alpha_mask = cv2.merge((img1_alpha, img1_alpha, img1_alpha))

                # Warp the triangles
                for i in range(0, len(dt)):
                    t1 = []
                    t2 = []

                    for j in range(0, 3):
                        t1.append(hull1[dt[i][j]])
                        t2.append(hull2[dt[i][j]])

                    warp_triangle(img1, warped_img, t1, t2)
                    warp_triangle(img1_alpha_mask, mask1, t1, t2)

                # Blur the mask before blending
                mask1 = cv2.GaussianBlur(mask1, (3, 3), 10)

                mask2 = (255.0, 255.0, 255.0) - mask1

                # Perform alpha blending of the two images
                temp1 = np.multiply(warped_img, (mask1 * (1.0 / 255)))
                temp2 = np.multiply(frame, (mask2 * (1.0 / 255)))
                output = temp1 + temp2
            else:
                dst_points = [
                    points2[int(list(points1.keys())[0])],
                    points2[int(list(points1.keys())[1])],
                ]
                tform = similarity_transform(list(points1.values()), dst_points)
                # Apply similarity transform to input image
                trans_img = cv2.warpAffine(img1, tform, (frame.shape[1], frame.shape[0]))
                trans_alpha = cv2.warpAffine(
                    img1_alpha, tform, (frame.shape[1], frame.shape[0])
                )
                mask1 = cv2.merge((trans_alpha, trans_alpha, trans_alpha))

                # Blur the mask before blending
                mask1 = cv2.GaussianBlur(mask1, (3, 3), 10)

                mask2 = (255.0, 255.0, 255.0) - mask1

                # Perform alpha blending of the two images
                temp1 = np.multiply(trans_img, (mask1 * (1.0 / 255)))
                temp2 = np.multiply(frame, (mask2 * (1.0 / 255)))
                output = temp1 + temp2

            frame = output = np.uint8(output)

        return output
