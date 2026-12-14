
"""
CS6476: Problem Set 3 Experiment file
This script consists of a series of function calls that run the ps3
implementation and output images so you can verify your results.
"""

import os
import numpy as np
import cv2

import ps3

IMG_DIR = "input_images"
VID_DIR = "input_videos"
OUT_DIR = "output"
if not os.path.isdir(OUT_DIR):
    os.makedirs(OUT_DIR)


def helper_for_part_4_and_5(video_name, fps, frame_ids, output_prefix,
                            counter_init, is_part5):

    video = os.path.join(VID_DIR, video_name)
    image_gen = ps3.video_frame_generator(video)

    image = image_gen.__next__()
    if image is None:
        raise ValueError("Could not read any frames from {}".format(video))
    h, w, d = image.shape

    out_path = os.path.join(
        OUT_DIR, "ar_{}-{}".format(output_prefix[4:], video_name)
    )
    video_out = mp4_video_writer(out_path, (w, h), fps)

    # Optional template image
    template = cv2.imread(os.path.join(IMG_DIR, "template.jpg"))

    if is_part5:
        advert = cv2.imread(os.path.join(IMG_DIR, "img-3-a-1.png"))
        src_points = ps3.get_corners_list(advert)

    output_counter = counter_init

    frame_num = 1

    # Consecutive video frames move only a little, so track each marker near
    # its previous position instead of repeating the full multi-scale/
    # rotation search every frame. This assumption only holds for a genuine
    # video sequence, which is why it lives here rather than inside
    # find_markers() itself -- see ps3.track_markers().
    prev_markers, prev_sizes = ps3._find_markers_with_sizes(image, template)
    markers = prev_markers

    while image is not None:

        print("Processing frame {}".format(frame_num))

        if frame_num > 1:
            tracked, tracked_sizes = ps3.track_markers(image, prev_markers, prev_sizes, template)
            if tracked is None:
                markers, sizes = ps3._find_markers_with_sizes(image, template)
            else:
                markers, sizes = tracked, tracked_sizes
            prev_markers, prev_sizes = markers, sizes

        if is_part5:
            homography = ps3.find_four_point_transform(src_points, markers)
            image = ps3.project_imageA_onto_imageB(advert, image, homography)

        else:
            
            for marker in markers:
                mark_location(image, marker)

        frame_id = frame_ids[(output_counter - 1) % 3]

        if frame_num == frame_id:
            out_str = output_prefix + "-{}.png".format(output_counter)
            save_image(out_str, image)
            output_counter += 1

        video_out.write(image)

        image = image_gen.__next__()

        frame_num += 1

    video_out.release()



def mp4_video_writer(filename, frame_size, fps=20):
    """Opens and returns a video for writing.

    Use the VideoWriter's `write` method to save images.
    Remember to 'release' when finished.

    Args:
        filename (string): Filename for saved video
        frame_size (tuple): Width, height tuple of output video
        fps (int): Frames per second
    Returns:
        VideoWriter: Instance of VideoWriter ready for writing
    """
    fourcc = cv2.VideoWriter_fourcc(*'MP4V')
    return cv2.VideoWriter(filename, fourcc, fps, frame_size)


def save_image(filename, image):
    """Convenient wrapper for writing images to the output directory."""
    output_path = os.path.join(OUT_DIR, filename)
    if not cv2.imwrite(output_path, image):
        raise IOError("Could not write image to {}".format(output_path))


def mark_location(image, pt):
    """Draws a dot on the marker center and writes the location as text nearby.

    Args:
        image (numpy.array): Image to draw on
        pt (tuple): (x, y) coordinate of marker center
    """
    color = (0, 50, 255)
    cv2.circle(image, pt, 3, color, -1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(image, "(x:{}, y:{})".format(*pt), (pt[0]+15, pt[1]), font, 0.5, color, 1)


def part_1():

    print("\nPart 1:")

    input_images = ['sim_clear_scene.jpg', 'sim_noisy_scene_1.jpg',
                    'sim_noisy_scene_2.jpg']
    output_images = ['ps3-1-a-1.png', 'ps3-1-a-2.png', 'ps3-1-a-3.png']

    # Optional template image
    template = cv2.imread(os.path.join(IMG_DIR, "template.jpg"))

    for img_in, img_out in zip(input_images, output_images):

        print("Input image: {}".format(img_in))

        # Open image and identify the four marker positions
        scene = cv2.imread(os.path.join(IMG_DIR, img_in))

        marker_positions = ps3.find_markers(scene, template)

        for marker in marker_positions:
            mark_location(scene, marker)

        save_image(img_out, scene)


def part_2():

    print("\nPart 2:")

    input_images = ['ps3-2-a_base.jpg', 'ps3-2-b_base.jpg',
                    'ps3-2-c_base.jpg', 'ps3-2-d_base.jpg', 'ps3-2-e_base.jpg']
    output_images = ['ps3-2-a-1.png', 'ps3-2-a-2.png', 'ps3-2-a-3.png',
                     'ps3-2-a-4.png', 'ps3-2-a-5.png']

    # Optional template image
    template = cv2.imread(os.path.join(IMG_DIR, "template.jpg"))

    for img_in, img_out in zip(input_images, output_images):

        print("Input image: {}".format(img_in))

        # Open image and identify the four marker positions
        scene = cv2.imread(os.path.join(IMG_DIR, img_in))

        markers = ps3.find_markers(scene, template)
        image_with_box = ps3.draw_box(scene, markers, 3)

        save_image(img_out, image_with_box)


def part_3():

    print("\nPart 3:")

    input_images = ['ps3-3-a_base.jpg', 'ps3-3-b_base.jpg', 'ps3-3-c_base.jpg']
    output_images = ['ps3-3-a-1.png', 'ps3-3-a-2.png', 'ps3-3-a-3.png']

    # Advertisement image
    advert = cv2.imread(os.path.join(IMG_DIR, "img-3-a-1.png"))
    src_points = ps3.get_corners_list(advert)

    # Optional template image
    template = cv2.imread(os.path.join(IMG_DIR, "template.jpg"))

    for img_in, img_out in zip(input_images, output_images):
        print("Input image: {}".format(img_in))

        # Open image and identify the four marker positions
        scene = cv2.imread(os.path.join(IMG_DIR, img_in))

        markers = ps3.find_markers(scene, template)

        homography = ps3.find_four_point_transform(src_points, markers)

        projected_img = ps3.project_imageA_onto_imageB(advert, scene,
                                                       homography)

        save_image(img_out, projected_img)


def part_4_a():

    print("\nPart 4a:")

    video_file = "ps3-4-a.mp4"
    frame_ids = [355, 555, 725]
    fps = 40

    helper_for_part_4_and_5(video_file, fps, frame_ids, "ps3-4-a", 1, False)

    video_file = "ps3-4-b.mp4"
    frame_ids = [97, 407, 435]
    fps = 40

    helper_for_part_4_and_5(video_file, fps, frame_ids, "ps3-4-a", 4, False)


def part_4_b():

    print("\nPart 4b:")

    video_file = "ps3-4-c.mp4"
    frame_ids = [47, 470, 691]
    fps = 40

    helper_for_part_4_and_5(video_file, fps, frame_ids, "ps3-4-b", 1, False)

    video_file = "ps3-4-d.mp4"
    frame_ids = [207, 367, 737]
    fps = 40

    helper_for_part_4_and_5(video_file, fps, frame_ids, "ps3-4-b", 4, False)


def part_5_a():

    print("\nPart 5a:")

    video_file = "ps3-4-a.mp4"
    frame_ids = [355, 555, 725]
    fps = 40

    helper_for_part_4_and_5(video_file, fps, frame_ids, "ps3-5-a", 1, True)

    video_file = "ps3-4-b.mp4"
    frame_ids = [97, 407, 435]
    fps = 40

    helper_for_part_4_and_5(video_file, fps, frame_ids, "ps3-5-a", 4, True)


def part_5_b():

    print("\nPart 5b:")

    video_file = "ps3-4-c.mp4"
    frame_ids = [47, 470, 691]
    fps = 40

    helper_for_part_4_and_5(video_file, fps, frame_ids, "ps3-5-b", 1, True)

    video_file = "ps3-4-d.mp4"
    frame_ids = [207, 367, 737]
    fps = 40

    helper_for_part_4_and_5(video_file, fps, frame_ids, "ps3-5-b", 4, True)


    

def part_6(path1, path2):
    correspondence = ps3.Mouse_Click_Correspondence()
    correspondence.driver(path1, path2)
    save_image("ps3-6-a-1.png", correspondence.img)
    save_image("ps3-6-a-2.png", correspondence.img2)


def part_7():
    # Load the correspondence points generated in Part 6.
    sxx1, sxx2, syy1, syy2 = [], [], [], []
    c1 = np.load('p1.npy')
    c2 = np.load('p2.npy')

    if c1.shape != (4, 2) or c2.shape != (4, 2):
        raise ValueError(
            "Part 7 requires exactly four (x, y) points from each image. "
            "Run part_6(path1, path2) first."
        )
    if len(np.unique(c1, axis=0)) != 4 or len(np.unique(c2, axis=0)) != 4:
        raise ValueError(
            "Correspondence points must be distinct. "
            "Run part_6(path1, path2) and select four distinct points per image."
        )
    c1_homogeneous = np.column_stack((c1, np.ones(4)))
    c2_homogeneous = np.column_stack((c2, np.ones(4)))
    if (np.linalg.matrix_rank(c1_homogeneous) < 3 or
            np.linalg.matrix_rank(c2_homogeneous) < 3):
        raise ValueError("Correspondence points must not all be collinear.")

    for cc1, cc2 in zip(c1, c2):
        sxx1.append(cc1[0])
        sxx2.append(cc2[0])
        syy1.append(cc1[1])
        syy2.append(cc2[1])

    sx1, sy1 = sxx1, syy1
    sx2, sy2 = sxx2, syy2

    points1, points2 = [], []
    for x, y in zip(sx1, sy1):
        points1.append((x, y))

    for x, y in zip(sx2, sy2):
        points2.append((x, y))

    # Use the student's four-point transform implementation. The point order
    # must be consistent between the two images.
    homography_parameters = ps3.find_four_point_transform(points2, points1)

    return homography_parameters




def part_9_a(homography_parameters, path1, path2):

    im_src = cv2.imread(path1, 1)
    im_dst = cv2.imread(path2, 1)

    cv2.namedWindow("Source Image", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Destination Image", cv2.WINDOW_NORMAL)

    cv2.imshow("Source Image", im_src)
    cv2.imshow("Destination Image", im_dst)
    
    
    mosaic = ps3.Image_Mosaic()
    im_warped = mosaic.image_warp_inv(im_src, im_dst, homography_parameters)


    cv2.namedWindow("Warped Source Image", cv2.WINDOW_NORMAL)
    im_warped = cv2.normalize(im_warped, None, 255, 0, cv2.NORM_MINMAX, cv2.CV_8UC1)
    save_image("warped_image_a.jpg", im_warped)
    cv2.imshow("Warped Source Image", im_warped)

    im_out_mosaic = mosaic.output_mosaic(im_src, im_warped)

    cv2.namedWindow("Output Mosaic Image", cv2.WINDOW_NORMAL)
    save_image("ps3-9-1.png", im_out_mosaic)
    cv2.imshow("Output Mosaic Image", im_out_mosaic)

    cv2.waitKey(0)


def part_9_b(path1, path2):
    """Part 9: automatic correspondence (Harris corners) + RANSAC homography,
    in place of the manual Part 6/7 clicking. Saves ps3-9-2.png.
    """
    print("\nPart 9b:")

    im_src = cv2.imread(path1, 1)
    im_dst = cv2.imread(path2, 1)

    homography, src_points, dst_points, inliers = ps3.find_correspondence_ransac(
        im_dst, im_src)
    print("Matched {} correspondences, {} RANSAC inliers".format(
        len(src_points), int(inliers.sum())))

    mosaic = ps3.Image_Mosaic()
    im_warped = mosaic.image_warp_inv(im_src, im_dst, homography)
    im_out_mosaic = mosaic.output_mosaic(im_src, im_warped)

    save_image("ps3-9-2.png", im_out_mosaic)





if __name__ == '__main__':
    print("--- Problem Set 3 ---")
    # Comment out the sections you want to skip

    part_1()
    part_2()
    part_3()
    part_4_a()
    part_4_b()
    part_5_a()
    part_5_b()
    
    path1 = os.path.join(IMG_DIR, "everest1.jpg")
    path2 = os.path.join(IMG_DIR, "everest2.jpg")
    # Run Part 6 once to generate p1.npy, p2.npy, and the report screenshots.
    part_6(path1, path2)

    # After selecting valid correspondence points, run Parts 7 and 9.
    homography_parameters = part_7()
    part_9_a(homography_parameters, path1, path2)

    part_9_b(path1, path2)


