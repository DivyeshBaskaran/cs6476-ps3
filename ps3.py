"""CS6476 Problem Set 3 starter code."""
import random

import cv2
import numpy as np
from scipy import ndimage


class Mouse_Click_Correspondence(object):

    def __init__(self, path1='', path2='', img1='', img2=''):
        self.sx1 = []
        self.sy1 = []
        self.sx2 = []
        self.sy2 = []
        self.img = img1
        self.img2 = img2
        self.path1 = path1
        self.path2 = path2


    def click_event(self, event, x, y, flags, params):
        # checking for left mouse clicks
        if event == cv2.EVENT_LBUTTONDOWN:
            # displaying the coordinates
            # on the Shell
            print('x y', x, ' ', y)

            sx1 = self.sx1
            sy1 = self.sy1

            sx1.append(x)
            sy1.append(y)

            # displaying the coordinates
            # on the image window
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(self.img, str(x) + ',' +
                        str(y), (x, y), font,
                        1, (255, 0, 0), 2)
            cv2.imshow('image 1', self.img)

            # checking for right mouse clicks
        if event == cv2.EVENT_RBUTTONDOWN:
            # displaying the coordinates
            # on the Shell
            print(x, ' ', y)

            # displaying the coordinates
            # on the image window
            font = cv2.FONT_HERSHEY_SIMPLEX
            b = self.img[y, x, 0]
            g = self.img[y, x, 1]
            r = self.img[y, x, 2]
            cv2.putText(self.img, str(b) + ',' +
                        str(g) + ',' + str(r),
                        (x, y), font, 1,
                        (255, 255, 0), 2)
            cv2.imshow('image 1', self.img)

        # driver function

    def click_event2(self, event2, x2, y2, flags, params):
        # checking for left mouse clicks
        if event2 == cv2.EVENT_LBUTTONDOWN:
            # displaying the coordinates
            # on the Shell
            print('x2 y2', x2, ' ', y2)

            sx2 = self.sx2
            sy2 = self.sy2

            sx2.append(x2)
            sy2.append(y2)

            # displaying the coordinates
            # on the image window
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(self.img2, str(x2) + ',' +
                        str(y2), (x2, y2), font,
                        1, (0, 255, 255), 2)
            cv2.imshow('image 2', self.img2)

            # checking for right mouse clicks
        if event2 == cv2.EVENT_RBUTTONDOWN:
            # displaying the coordinates
            # on the Shell
            print(x2, ' ', y2)

            # displaying the coordinates
            # on the image window
            font = cv2.FONT_HERSHEY_SIMPLEX
            b = self.img2[y2, x2, 0]
            g = self.img2[y2, x2, 1]
            r = self.img2[y2, x2, 2]
            cv2.putText(self.img2, str(b) + ',' +
                        str(g) + ',' + str(r),
                        (x2, y2), font, 1,
                        (255, 255, 0), 2)
            cv2.imshow('image 2', self.img2)

    # driver function
    def driver(self, path1, path2):
        # reading the image
        # path = r'D:\GaTech\TA - CV\ps05\ps05\ps5-1-b-1.png'
        #path1 = r'1a_notredame.jpg'
        #path2 = r'1b_notredame.jpg'


        #path1 = self.path1
        #path2 = self.path2

        # path1 = r'crop1.jpg'
        # path2 = r'crop2.jpg'

        self.img = cv2.imread(path1, 1)
        self.img2 = cv2.imread(path2, 1)

        if self.img is None or self.img2 is None:
            raise ValueError("Could not read both correspondence images.")

        # displaying the image
        cv2.namedWindow("image 1", cv2.WINDOW_NORMAL)
        cv2.imshow('image 1', self.img)
        cv2.namedWindow("image 2", cv2.WINDOW_NORMAL)
        cv2.imshow('image 2', self.img2)

        # setting mouse handler for the image
        # and calling the click_event() function
        cv2.setMouseCallback('image 1', self.click_event)
        cv2.setMouseCallback('image 2', self.click_event2)

        # wait for a key to be pressed to exit

        cv2.waitKey(0)
        # close the window
        cv2.destroyAllWindows()

        if len(self.sx1) != 4 or len(self.sx2) != 4:
            raise ValueError("Select exactly four points in each image.")

        print('sx1 sy1', self.sx1, self.sy1)
        print('sx2 sy2', self.sx2, self.sy2)

        points1, points2 = [], []
        for x, y in zip(self.sx1, self.sy1):
            points1.append((x, y))

        points_1 = np.array(points1)

        for x, y in zip(self.sx2, self.sy2):
            points2.append((x, y))

        points_2 = np.array(points2)

        if (len(np.unique(points_1, axis=0)) != 4 or
                len(np.unique(points_2, axis=0)) != 4):
            raise ValueError("Select four distinct points in each image.")
        if (np.linalg.matrix_rank(np.column_stack((points_1, np.ones(4)))) < 3 or
                np.linalg.matrix_rank(np.column_stack((points_2, np.ones(4)))) < 3):
            raise ValueError("Selected points must not all be collinear.")

        np.save('p1.npy', points_1)
        np.save('p2.npy', points_2)



def euclidean_distance(p0, p1):
    """Get the distance between two (x,y) points

    Args:
        p0 (tuple): Point 1
        p1 (tuple): Point 2
    Return:
        float: The distance between points
    """
    return float(np.hypot(p0[0] - p1[0], p0[1] - p1[1]))


def get_corners_list(image):
    """List of image corner coordinates used in warping.

    Args:
        image (numpy.array of float64): image array.
    Returns:
        list: List of four (x, y) tuples
            in the order [top-left, bottom-left, top-right, bottom-right]
    """
    height, width = image.shape[:2]
    return [(0, 0), (0, height - 1), (width - 1, 0), (width - 1, height - 1)]


_QUAD_N = 32
_QUAD_THETAS = np.linspace(0, 2 * np.pi, _QUAD_N, endpoint=False)
_QUAD_COS = np.cos(_QUAD_THETAS)
_QUAD_SIN = np.sin(_QUAD_THETAS)
_QUAD_K2_WEIGHTS = np.exp(-2j * np.pi * 2 * np.arange(_QUAD_N) / _QUAD_N)


def _quadrant_scores_batch(gray, cxs, cys, r):
    h, w = gray.shape
    rad = r * 0.55
    xs = cxs[:, None] + rad * _QUAD_COS[None, :]
    ys = cys[:, None] + rad * _QUAD_SIN[None, :]

    valid = ((xs.min(axis=1) >= 0) & (xs.max(axis=1) < w) &
             (ys.min(axis=1) >= 0) & (ys.max(axis=1) < h))
    xi = np.clip(np.round(xs), 0, w - 1).astype(np.intp)
    yi = np.clip(np.round(ys), 0, h - 1).astype(np.intp)

    vals = gray[yi, xi]
    contrast = vals.std(axis=1)
    vals = vals - vals.mean(axis=1, keepdims=True)
    coeff = np.sum(vals * _QUAD_K2_WEIGHTS[None, :], axis=1)
    energy = np.sum(vals * vals, axis=1) + 1e-6
    score = (np.abs(coeff) ** 2) / (_QUAD_N * energy)

    combined = score * contrast
    combined[~valid] = -1.0
    return combined


def _refine_center_vectorized(gray, cx, cy, r, search=6.0, step=1.0,
                              fine_search=1.2, fine_step=0.3, radius_scales=(1.0,)):
    coarse_off = np.arange(-search, search + 0.1, step)
    coarse_dx, coarse_dy = (g.ravel() for g in np.meshgrid(coarse_off, coarse_off))
    fine_off = np.arange(-fine_search, fine_search + 0.01, fine_step)
    fine_dx, fine_dy = (g.ravel() for g in np.meshgrid(fine_off, fine_off))

    best_cx, best_cy, best_r, best_score = cx, cy, r, -1.0
    for rr in (r * s for s in radius_scales):
        scores = _quadrant_scores_batch(gray, cx + coarse_dx, cy + coarse_dy, rr)
        best = np.argmax(scores)
        if scores[best] > best_score:
            best_cx, best_cy, best_r, best_score = (
                cx + coarse_dx[best], cy + coarse_dy[best], rr, scores[best])

    scores = _quadrant_scores_batch(gray, best_cx + fine_dx, best_cy + fine_dy, best_r)
    best = np.argmax(scores)
    if scores[best] > best_score:
        best_cx, best_cy, best_score = best_cx + fine_dx[best], best_cy + fine_dy[best], scores[best]

    return best_score, best_cx, best_cy, best_r


def _template_match_peaks(gray, tmpl_gray, top_n=6):
    th, tw = tmpl_gray.shape[:2]
    if th >= gray.shape[0] or tw >= gray.shape[1]:
        return []
    result = cv2.matchTemplate(gray, tmpl_gray, cv2.TM_CCOEFF_NORMED)
    work = result.copy()
    peaks = []
    sep = max(th, tw) // 2
    for _ in range(top_n):
        _, maxval, _, max_loc = cv2.minMaxLoc(work)
        if maxval <= -1e8:
            break
        col, row = max_loc
        peaks.append((col + tw / 2.0, row + th / 2.0, maxval, tw, th))
        r0, r1 = max(row - sep, 0), min(row + sep, work.shape[0])
        c0, c1 = max(col - sep, 0), min(col + sep, work.shape[1])
        work[r0:r1, c0:c1] = -1e9
    return peaks


def _find_markers_full_search(gray_full, tmpl_gray_full, gray_f):
    H, W = gray_full.shape[:2]
    work_w = 400
    scale_down = min(1.0, work_w / float(W))
    if scale_down < 1.0:
        small = cv2.resize(gray_full, (int(W * scale_down), int(H * scale_down)))
    else:
        small = gray_full
        scale_down = 1.0
    small = cv2.medianBlur(small, 5)
    small = cv2.GaussianBlur(small, (5, 5), 1.0)

    fractions = [0.025, 0.035, 0.045, 0.055, 0.065, 0.08, 0.10, 0.13, 0.16,
                0.20, 0.25, 0.30, 0.36, 0.43]
    angles = range(0, 180, 15)
    sw = small.shape[1]

    candidates = []
    for frac in fractions:
        size = max(9, int(round(sw * frac)))
        resized_tmpl = cv2.resize(tmpl_gray_full, (size, size))
        for angle in angles:
            variant = ndimage.rotate(resized_tmpl, angle, reshape=False, mode='nearest')
            for (cx, cy, score, tw, th) in _template_match_peaks(small, variant.astype(np.uint8)):
                candidates.append((cx / scale_down, cy / scale_down, score,
                                    (tw / scale_down + th / scale_down) / 2.0))

    candidates.sort(key=lambda c: c[2], reverse=True)
    picked = []
    for cand in candidates:
        cx, cy, score, size_full = cand
        if all(np.hypot(cx - p[0], cy - p[1]) > max(size_full, p[3]) * 0.6 for p in picked):
            picked.append(cand)

    refined = []
    for (cx, cy, score, size_full) in picked:
        qscore, rcx, rcy, rr = _refine_center_vectorized(
            gray_f, cx, cy, size_full / 2.0, search=6.0, step=1.0,
            radius_scales=(0.85, 0.92, 1.0, 1.08, 1.15))
        refined.append((qscore, rcx, rcy, rr))

    refined.sort(key=lambda t: -t[0])
    final = []
    for item in refined:
        _, cx, cy, r = item
        if all(np.hypot(cx - p[1], cy - p[2]) > r for p in final):
            final.append(item)
        if len(final) >= 4:
            break
    return final


def _find_markers_by_contour(gray):
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 20:
            continue
        (cx, cy), radius = cv2.minEnclosingCircle(c)
        circle_area = np.pi * radius * radius
        if circle_area == 0:
            continue
        circularity = area / circle_area
        if circularity > 0.5:
            candidates.append((circularity, cx, cy, radius))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [(1.0, cx, cy, r) for (_, cx, cy, r) in candidates[:4]]


def _denoise_for_refinement(gray):
    denoised = cv2.medianBlur(gray, 5)
    denoised = cv2.GaussianBlur(denoised, (0, 0), 1.5)
    return denoised.astype(np.float64)


def _corner_role_order(points):
    idx_sorted = sorted(range(len(points)), key=lambda i: points[i][0] + points[i][1])
    top_left, bottom_right = idx_sorted[0], idx_sorted[-1]
    middle = sorted(idx_sorted[1:-1], key=lambda i: points[i][0] - points[i][1])
    bottom_left, top_right = middle[0], middle[-1]
    return [top_left, bottom_left, top_right, bottom_right]


def _find_markers_with_sizes(image, template=None):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    gray_f = _denoise_for_refinement(gray)

    if template is not None:
        tmpl_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY) if template.ndim == 3 else template
        final = _find_markers_full_search(gray, tmpl_gray, gray_f)
    else:
        final = _find_markers_by_contour(gray)

    points = [(f[1], f[2]) for f in final]
    sizes = [f[3] for f in final]
    order = _corner_role_order(points)

    def to_int(p):
        return (int(round(p[0])), int(round(p[1])))

    ordered_points = [to_int(points[i]) for i in order]
    ordered_sizes = [sizes[i] for i in order]
    return ordered_points, ordered_sizes


def find_markers(image, template=None):
    """Finds four corner markers.

    Use a combination of circle finding and convolution to find the
    four markers in the image.

    Args:
        image (numpy.array of uint8): image array.
        template (numpy.array of uint8): template of the markers
    Returns:
        list: List of four (x, y) tuples
            in the order [top-left, bottom-left, top-right, bottom-right]
    """
    points, _ = _find_markers_with_sizes(image, template)
    return points


_TRACK_VERIFY_ANGLES = range(0, 180, 30)


def _template_verify_score(gray, tmpl_gray, cx, cy, r):
    h, w = gray.shape
    size = max(8, int(round(r * 2)))
    half = size // 2
    x0, y0 = int(round(cx)) - half, int(round(cy)) - half
    x1, y1 = x0 + size, y0 + size

    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if cx1 <= cx0 or cy1 <= cy0:
        return -1.0
    patch = gray[cy0:cy1, cx0:cx1].astype(np.uint8)
    pad = (cy0 - y0, y1 - cy1, cx0 - x0, x1 - cx1)
    if any(pad):
        patch = cv2.copyMakeBorder(patch, *pad, cv2.BORDER_REPLICATE)

    resized_tmpl = cv2.resize(tmpl_gray, (size, size))
    best = -1.0
    for angle in _TRACK_VERIFY_ANGLES:
        variant = ndimage.rotate(resized_tmpl, angle, reshape=False, mode='nearest').astype(np.uint8)
        result = cv2.matchTemplate(patch, variant, cv2.TM_CCOEFF_NORMED)
        best = max(best, float(result.max()))
    return best


def track_markers(image, prev_points, prev_sizes, template=None, min_confidence=15.0,
                  min_template_score=0.35):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    gray_f = _denoise_for_refinement(gray)
    tmpl_gray = None
    if template is not None:
        tmpl_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY) if template.ndim == 3 else template

    radius_scales = (0.85, 0.92, 1.0, 1.08, 1.15)

    points, sizes = [], []
    for (mx, my), r in zip(prev_points, prev_sizes):
        best_score, cx, cy, r = _refine_center_vectorized(
            gray_f, mx, my, r, search=12.0, step=2.0, radius_scales=radius_scales)

        if best_score < min_confidence:
            return None, None

        if tmpl_gray is not None:
            template_score = _template_verify_score(gray_f.astype(np.uint8), tmpl_gray, cx, cy, r)
            if template_score < min_template_score:
                return None, None

        points.append((int(round(cx)), int(round(cy))))
        sizes.append(r)

    return points, sizes


def draw_box(image, markers, thickness=1):
    """Draw 1-pixel width lines connecting box markers.

    Use your find_markers method to find the corners.
    Use cv2.line and leave the default "thickness" and "lineType".

    Args:
        image (numpy.array of uint8): image array
        markers(list of tuple): the points where the markers were located
        thickness(int): thickness of line used to draw the boxes edges
    Returns:
        numpy.array: image with lines drawn.
    """
    out_image = image.copy()
    top_left, bottom_left, top_right, bottom_right = (tuple(map(int, p)) for p in markers)
    color = (0, 0, 255)

    cv2.line(out_image, top_left, bottom_left, color, thickness)
    cv2.line(out_image, top_left, top_right, color, thickness)
    cv2.line(out_image, bottom_right, top_right, color, thickness)
    cv2.line(out_image, bottom_right, bottom_left, color, thickness)

    return out_image


def project_imageA_onto_imageB(imageA, imageB, homography):
    """Using the four markers in imageB, project imageA into the marked area.

    You should have used your find_markers method to find the corners and then
    compute the homography matrix prior to using this function.

    Args:
        imageA (numpy.array of uint8): source image array
        imageB (numpy.array of uint8): destination image array
        homography (numpy.array): Perspective transformation matrix, 3 x 3
    Returns:
        numpy.array: combined image
    """

    out_image = imageB.copy()

    h, w = imageB.shape[:2]
    src_h, src_w = imageA.shape[:2]

    inv_h = np.linalg.inv(homography)

    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    ones = np.ones_like(xs, dtype=np.float64)
    dest_homogeneous = np.stack(
        [xs.astype(np.float64), ys.astype(np.float64), ones]).reshape(3, -1)

    src_homogeneous = inv_h.dot(dest_homogeneous)
    src_homogeneous /= src_homogeneous[2]

    map_x = src_homogeneous[0].reshape(h, w).astype(np.float32)
    map_y = src_homogeneous[1].reshape(h, w).astype(np.float32)

    warped = cv2.remap(imageA, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    valid = (map_x >= 0) & (map_x <= src_w - 1) & (map_y >= 0) & (map_y <= src_h - 1)
    out_image[valid] = warped[valid]

    return out_image


def find_four_point_transform(srcPoints, dstPoints):
    """Solves for and returns a perspective transform.

    Each source and corresponding destination point must be at the
    same index in the lists.

    Do not use the following functions (you will implement this yourself):
        cv2.findHomography
        cv2.getPerspectiveTransform
    Hint: You will probably need to use least squares to solve this.
    Args:
        srcPoints (list): List of four (x,y) source points
        dstPoints (list): List of four (x,y) destination points
    Returns:
        numpy.array: 3 by 3 homography matrix of floating point values
    """
    A = []
    b = []
    for (x, y), (xp, yp) in zip(srcPoints, dstPoints):
        A.append([x, y, 1, 0, 0, 0, -x * xp, -y * xp])
        A.append([0, 0, 0, x, y, 1, -x * yp, -y * yp])
        b.append(xp)
        b.append(yp)

    A = np.array(A, dtype=np.float64)
    b = np.array(b, dtype=np.float64)

    h, *_ = np.linalg.lstsq(A, b, rcond=None)

    homography = np.array([
        [h[0], h[1], h[2]],
        [h[3], h[4], h[5]],
        [h[6], h[7], 1.0],
    ])

    return homography


def video_frame_generator(filename):
    """A generator function that returns a frame on each 'next()' call.

    Will return 'None' when there are no frames left.

    Args:
        filename (string): Filename
    """

    # VideoCapture setup is provided; implement the frame-reading loop below.
    video = cv2.VideoCapture(filename)

    ok, frame = video.read()
    while ok:
        yield frame
        ok, frame = video.read()

    # Release the video and yield one final None value after all frames.
    video.release()
    yield None



class Automatic_Corner_Detection(object):

    def __init__(self):

        self.SOBEL_X = np.array(
            [
                [-1, 0, 1],
                [-2, 0, 2],
                [-1, 0, 1]
            ]).astype(np.float32)
        self.SOBEL_Y = np.array(
            [
                [-1, -2, -1],
                [0, 0, 0],
                [1, 2, 1]
            ]).astype(np.float32)



    def gradients(self, image_bw):
        '''Use convolution with Sobel filters to calculate the image gradient at each
            pixel location
            Input -
            :param image_bw: A numpy array of shape (M,N) containing the grayscale image
            Output -
            :return Ix: Array of shape (M,N) representing partial derivatives of image
                    in x-direction
            :return Iy: Array of shape (M,N) representing partial derivative of image
                    in y-direction
        '''

        image = image_bw.astype(np.float64)
        Ix = cv2.filter2D(image, -1, self.SOBEL_X, borderType=cv2.BORDER_CONSTANT)
        Iy = cv2.filter2D(image, -1, self.SOBEL_Y, borderType=cv2.BORDER_CONSTANT)

        return Ix, Iy



    def second_moments(self, image_bw, ksize=7, sigma=10):
        """ Compute second moments from image.
            Compute image gradients, Ix and Iy at each pixel, the mixed derivatives and then the
            second moments (sx2, sxsy, sy2) at each pixel,using convolution with a Gaussian filter. You may call the
            previously written function for obtaining the gradients here.
            Input -
            :param image_bw: array of shape (M,N) containing the grayscale image
            :param ksize: size of 2d Gaussian filter
            :param sigma: standard deviation of Gaussian filter
            Output -
            :return sx2: np array of shape (M,N) containing the second moment in x direction
            :return sy2: np array of shape (M,N) containing the second moment in y direction
            :return sxsy: np array of shape (M,N) containing the second moment in the x then the
                    y direction
        """

        Ix, Iy = self.gradients(image_bw)

        def blur(channel):
            return cv2.GaussianBlur(channel, (ksize, ksize), sigma, sigmaY=sigma,
                                     borderType=cv2.BORDER_CONSTANT)

        sx2 = blur(Ix * Ix)
        sy2 = blur(Iy * Iy)
        sxsy = blur(Ix * Iy)

        return sx2, sy2, sxsy


    def harris_response_map(self, image_bw, ksize=7, sigma=5, alpha=0.05):
        """Compute the Harris cornerness score at each pixel (See Szeliski 7.1.1)
            R = det(M) - alpha * (trace(M))^2
            where M = [S_xx S_xy;
                       S_xy  S_yy],
                  S_xx = Gk * I_xx
                  S_yy = Gk * I_yy
                  S_xy  = Gk * I_xy,
            and * is a convolutional operation over a Gaussian kernel of size (k, k).
            (You can verify that this is equivalent to taking a (Gaussian) weighted sum
            over the window of size (k, k), see how convolutional operation works here:
                http://cs231n.github.io/convolutional-networks/)
            Ix, Iy are simply image derivatives in x and y directions, respectively.
            Input-
            :param image_bw: array of shape (M,N) containing the grayscale image
            :param ksize: size of 2d Gaussian filter
            :param sigma: standard deviation of gaussian filter
            :param alpha: scalar term in Harris response score
            Output-
            :return R: np array of shape (M,N), indicating the corner score of each pixel.
            """


        sx2, sy2, sxsy = self.second_moments(image_bw, ksize=ksize, sigma=sigma)

        det_M = sx2 * sy2 - sxsy ** 2
        trace_M = sx2 + sy2
        R = det_M - alpha * (trace_M ** 2)

        R = R - np.min(R)
        R = R / np.max(R)

        return R


    def nms_maxpool(self, R, k, ksize):
        """ Get top k interest points that are local maxima over (ksize,ksize)
        neighborhood.
        One simple way to do non-maximum suppression is to simply pick a
        local maximum over some window size (u, v). Note that this would give us all local maxima even when they
        have a really low score compare to other local maxima. It might be useful
        to threshold out low value score before doing the pooling.
        Threshold globally everything below the median to zero, and then
        MaxPool over a 7x7 kernel. This will fill every entry in the subgrids
        with the maximum nearby value. Binarize the image according to
        locations that are equal to their maximum. Multiply this binary
        image, multiplied with the cornerness response values.
        Args:
            R: np array of shape (M,N) with score response map
            k: number of interest points (take top k by confidence)
            ksize: kernel size of max-pooling operator
        Returns:
            x: np array of shape (k,) containing x-coordinates of interest points
            y: np array of shape (k,) containing y-coordinates of interest points
        """



        threshold = np.median(R)
        suppressed = np.where(R < threshold, 0.0, R)

        pooled = ndimage.maximum_filter(suppressed, size=ksize, mode='constant', cval=0.0)
        local_maxima = (suppressed == pooled) & (suppressed > 0)
        scores = suppressed * local_maxima

        ys, xs = np.nonzero(scores)
        vals = scores[ys, xs]
        order = np.argsort(vals)[::-1][:k]

        return xs[order], ys[order]


    def harris_corner(self, image_bw, k=100):
        """
            Implement the Harris Corner detector. You can call harris_response_map(), nms_maxpool() functions here.
            Input-
            :param image_bw: array of shape (M,N) containing the grayscale image
            :param k: maximum number of interest points to retrieve
            Output-
            :return x: np array of shape (p,) containing x-coordinates of interest points
            :return y: np array of shape (p,) containing y-coordinates of interest points
            """

        R = self.harris_response_map(image_bw)
        x1, y1 = self.nms_maxpool(R, k, ksize=7)

        return x1, y1





class Image_Mosaic(object):

    def __init__(self):
        pass

    def _canvas_params(self, src_shape):
        h, w = src_shape[:2]
        canvas_h, canvas_w = h, w * 2
        y_off, x_off = 0, 0
        return canvas_h, canvas_w, y_off, x_off

    def image_warp_inv(self, im_src, im_dst, H):
        '''
        Input -
        :param im_src: Image 1
        :param im_dst: Image 2
        :param H: numpy ndarray - 3x3 homography matrix
        Output -
        :return: Inverse Warped Resulting Image
        '''
        h_dst, w_dst = im_dst.shape[:2]
        canvas_h, canvas_w, y_off, x_off = self._canvas_params(im_src.shape)

        H_inv = np.linalg.inv(H)

        xs, ys = np.meshgrid(np.arange(canvas_w), np.arange(canvas_h))
        xs_src = (xs - x_off).astype(np.float64)
        ys_src = (ys - y_off).astype(np.float64)
        ones = np.ones_like(xs_src)

        homogeneous = np.stack([xs_src.ravel(), ys_src.ravel(), ones.ravel()])
        mapped = H_inv.dot(homogeneous)
        mapped /= mapped[2]

        map_x = mapped[0].reshape(canvas_h, canvas_w).astype(np.float32)
        map_y = mapped[1].reshape(canvas_h, canvas_w).astype(np.float32)

        warped = cv2.remap(im_dst, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        valid = (map_x >= 0) & (map_x <= w_dst - 1) & (map_y >= 0) & (map_y <= h_dst - 1)

        if im_dst.ndim == 3:
            canvas_shape = (canvas_h, canvas_w, im_dst.shape[2])
        else:
            canvas_shape = (canvas_h, canvas_w)
        warped_img = np.zeros(canvas_shape, dtype=im_dst.dtype)
        warped_img[valid] = warped[valid]

        return warped_img


    def output_mosaic(self, img_src, img_warped):
        '''
        Input -
        :param img_src: Image 1
        :param img_warped: Warped Image
        Output -
        :return: Output image mosaic
        '''
        _, _, y_off, x_off = self._canvas_params(img_src.shape)
        h_src, w_src = img_src.shape[:2]

        out_image = np.zeros_like(img_warped)
        out_image[y_off:y_off + h_src, x_off:x_off + w_src] = img_src

        im_mos_out = np.maximum(out_image, img_warped)

        return im_mos_out


def _harris_descriptors(gray, k=200, patch=15):
    detector = Automatic_Corner_Detection()
    xs, ys = detector.harris_corner(gray.astype(np.float64), k=k)

    half = patch // 2
    padded = cv2.copyMakeBorder(gray, half, half, half, half,
                                 cv2.BORDER_REFLECT).astype(np.float64)

    points, descriptors = [], []
    for x, y in zip(xs, ys):
        window = padded[y:y + patch, x:x + patch].ravel()
        window = window - window.mean()
        norm = np.linalg.norm(window)
        if norm < 1e-6:
            continue
        points.append((int(x), int(y)))
        descriptors.append(window / norm)

    descriptors = np.array(descriptors) if descriptors else np.zeros((0, patch * patch))
    return points, descriptors


def _match_descriptors(points1, descriptors1, points2, descriptors2):
    if len(points1) == 0 or len(points2) == 0:
        return [], []

    similarity = descriptors1.dot(descriptors2.T)
    best2_for_1 = np.argmax(similarity, axis=1)
    best1_for_2 = np.argmax(similarity, axis=0)

    src_points, dst_points = [], []
    for i, j in enumerate(best2_for_1):
        if best1_for_2[j] == i:
            src_points.append(points1[i])
            dst_points.append(points2[j])

    return src_points, dst_points


def ransac_homography(src_points, dst_points, num_iters=2000, threshold=3.0,
                      seed=None):
    src = np.array(src_points, dtype=np.float64)
    dst = np.array(dst_points, dtype=np.float64)
    n = len(src)
    if n < 4:
        raise ValueError("Need at least four correspondences for RANSAC.")

    rng = random.Random(seed)
    src_h = np.hstack([src, np.ones((n, 1))])

    best_inliers = None
    best_count = -1

    for _ in range(num_iters):
        idx = rng.sample(range(n), 4)
        try:
            H = find_four_point_transform(
                [tuple(p) for p in src[idx]], [tuple(p) for p in dst[idx]])
        except np.linalg.LinAlgError:
            continue

        projected = src_h.dot(H.T)
        projected = projected[:, :2] / projected[:, 2:3]
        errors = np.linalg.norm(projected - dst, axis=1)
        inliers = errors < threshold
        count = int(inliers.sum())

        if count > best_count:
            best_count = count
            best_inliers = inliers

    if best_inliers is None or best_count < 4:
        raise ValueError("RANSAC failed to find a valid homography.")

    H_refined = find_four_point_transform(
        [tuple(p) for p in src[best_inliers]], [tuple(p) for p in dst[best_inliers]])

    return H_refined, best_inliers


def find_correspondence_ransac(image_src, image_dst, k=200, patch=15,
                               num_iters=2000, threshold=3.0, seed=None):
    gray_src = cv2.cvtColor(image_src, cv2.COLOR_BGR2GRAY) if image_src.ndim == 3 else image_src
    gray_dst = cv2.cvtColor(image_dst, cv2.COLOR_BGR2GRAY) if image_dst.ndim == 3 else image_dst

    points_src, desc_src = _harris_descriptors(gray_src, k=k, patch=patch)
    points_dst, desc_dst = _harris_descriptors(gray_dst, k=k, patch=patch)

    src_points, dst_points = _match_descriptors(points_src, desc_src, points_dst, desc_dst)
    if len(src_points) < 4:
        raise ValueError("Not enough matched corner correspondences for RANSAC.")

    H, inliers = ransac_homography(src_points, dst_points, num_iters=num_iters,
                                   threshold=threshold, seed=seed)
    return H, src_points, dst_points, inliers
