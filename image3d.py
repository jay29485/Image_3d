import cv2
import glob
import numpy as np
import matplotlib.pyplot as plt
import imageio
import imageio.v2 as imageio
from OpenGL import GL, GLU
from OpenGL.GLUT import GLUT  

def load_images(filenames):
    return [imageio.imread(filename) for filename in filenames]

filenames = list(sorted(glob.glob("C:/Users/karun/OneDrive/Desktop/ad/*.jpg")))


print(f"Number of images found: {len(filenames)}")

if len(filenames) == 0:
    print("No images found.")
else:
  
    imgs = load_images(filenames)

    
    orb = cv2.ORB_create()

   
    keypoints_list = []
    descriptors_list = []

   
    for img in imgs:
      
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        
      
        keypoints, descriptors = orb.detectAndCompute(gray, None)
        
        
        keypoints_list.append(keypoints)
        descriptors_list.append(descriptors)

        
        img_with_keypoints = cv2.drawKeypoints(img, keypoints, None, color=(0, 255, 0))
        
       
        plt.figure()
        plt.imshow(img_with_keypoints)
        plt.title("Keypoints detected")
        plt.show()

    
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    

    matched_points = []

    for i in range(1, len(filenames)):
       
        matches = bf.match(descriptors_list[i-1], descriptors_list[i])
        
       
        matches = sorted(matches, key=lambda x: x.distance)

       
        img1_pts = np.float32([keypoints_list[i-1][m.queryIdx].pt for m in matches]).reshape(-1, 1, 2).copy()
        img2_pts = np.float32([keypoints_list[i][m.trainIdx].pt for m in matches]).reshape(-1, 1, 2).copy()

        matched_points.append((img1_pts, img2_pts))

     
        img_matches = cv2.drawMatches(imgs[i-1], keypoints_list[i-1], imgs[i], keypoints_list[i], matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        
       
        plt.figure()
        plt.imshow(img_matches)
        plt.title(f"Matched Features between Image {i-1} and Image {i}")
        plt.show()

    
    if len(matched_points) > 0:
        img1_pts, img2_pts = matched_points[0]
        
        
        camera_matrix = np.array([[1000, 0, 320],
                                  [0, 1000, 240],
                                  [0, 0, 1]], dtype=float)

       
        E, mask = cv2.findEssentialMat(img1_pts, img2_pts, camera_matrix)

      
        _, R, T, mask = cv2.recoverPose(E, img1_pts, img2_pts, camera_matrix)

       
        print("Rotation Matrix R:")
        print(R)
        print("Translation Vector T:")
        print(T)

      
        object_points = np.array([
            [0, 0, 0],  
            [0, 1, 0],  
            [1, 1, 0],  
            [1, 0, 0],  
            [0, 0, 1],  
            [0, 1, 1],  
            [1, 1, 1],  
            [1, 0, 1],  
        ], dtype=np.float32)

       
        projected_points, _ = cv2.projectPoints(object_points, R, T, camera_matrix, distCoeffs=None)

     
        img_with_projection = imgs[0].copy()  
        for pt in projected_points:
            x, y = pt[0]
            cv2.circle(img_with_projection, (int(x), int(y)), 5, (255, 0, 0), -1)

      
        plt.figure()
        plt.imshow(img_with_projection)
        plt.title("Projected 3D Points on 2D Image")
        plt.show()

import pygame
import numpy as np
import cv2
import imageio
from OpenGL.GL import *
from OpenGL.GLUT import *
from OpenGL.GLU import *
import math

def init_gl():
    pygame.init()
    pygame.display.set_mode((800, 600), pygame.DOUBLEBUF | pygame.OPENGL)
    glClearColor(0.0, 0.0, 0.0, 1.0)
    glEnable(GL_TEXTURE_2D)  
    glDisable(GL_DEPTH_TEST)  
    gluPerspective(45, 1.0, 0.1, 100.0)
    glTranslatef(0.0, 0.0, -5)


def load_image(image_path):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  
    return img


def load_texture(image):
    texture = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, texture)
    
   
    glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    
   
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, image.shape[1], image.shape[0], 0, GL_RGB, GL_UNSIGNED_BYTE, image)
    return texture


def draw_textured_quad():
    glBegin(GL_QUADS)
    glTexCoord2f(0, 0)
    glVertex3f(-2, -1, 0)  
    glTexCoord2f(1, 0)
    glVertex3f(2, -1, 0)
    glTexCoord2f(1, 1)
    glVertex3f(2, 1, 0)
    glTexCoord2f(0, 1)
    glVertex3f(-2, 1, 0)
    glEnd()


def display(image_texture):
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    
    glPushMatrix()
    
    
    time = pygame.time.get_ticks() / 10000.0  
    
    
    glRotatef(time * 50, 1, 0, 0)  
    glRotatef(time * 50, 0, 1, 0)  
    
    
    glTranslatef(0.0, math.sin(time * 2) * 0.5, 0.0)  
    
    
    glBindTexture(GL_TEXTURE_2D, image_texture)
    draw_textured_quad()  
    
    glPopMatrix()
    pygame.display.flip()


def run_ar():
    image_path = 'C:/Users/karun/OneDrive/Desktop/ad/a.jpg'  
    image = load_image(image_path)
    
    init_gl()
    
  
    image_texture = load_texture(image)
    

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
        
        display(image_texture)


run_ar()

import cv2
import numpy as np
import matplotlib.pyplot as plt


img1 = cv2.imread("C:/Users/karun/OneDrive/Desktop/ad/a.jpg")  
img2 = cv2.imread("C:/Users/karun/OneDrive/Desktop/ad/b.jpg")  


gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)


orb = cv2.ORB_create(nfeatures=500)  # Increase number of features
kp1, des1 = orb.detectAndCompute(gray1, None)
kp2, des2 = orb.detectAndCompute(gray2, None)


bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
matches = bf.knnMatch(des1, des2, k=2)


good_matches = []
for m, n in matches:
    if m.distance < 0.85 * n.distance:  
        good_matches.append(m)


if len(good_matches) > 10:
    
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

  
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)  

 
    mask = mask.ravel().tolist()
    inliers = [good_matches[i] for i in range(len(mask)) if mask[i] == 1]
    outliers = [good_matches[i] for i in range(len(mask)) if mask[i] == 0]

   
    img_outliers = cv2.drawMatches(img1, kp1, img2, kp2, outliers, None, matchColor=(255, 0, 0), flags=2)  
    img_final = cv2.drawMatches(img1, kp1, img2, kp2, inliers, img_outliers, matchColor=(0, 255, 0), flags=2)  
 
    plt.figure(figsize=(12, 6))
    plt.imshow(img_final)
    plt.title("Inliers (Green)  - RANSAC Filtering")
    plt.show()
else:
    print("Not enough good matches were found!")
    
    
import cv2 as cv
import numpy as np
from matplotlib import pyplot as plt

def drawlines(img1, img2, lines, pts1, pts2):
    """img1 - image on witch we draw the epilines for the points in img2
       lines - corresponding epilines"""
    r, c = img1.shape
    img1 = cv.cvtColor(img1, cv.COLOR_GRAY2BGR)
    img2 = cv.cvtColor(img2, cv.COLOR_GRAY2BGR)
    for r,pt1,pt2 in zip(lines, pts1, pts2):
        color = tuple(np.random.randint(0, 255, 3).tolist())
        x0, y0 = map(int, [0, -r[0]/r[1]])
        x1, y1 = map(int, [c, -(r[2] + r[0]*c/r[1])])
        img1 = cv.line(img1, (x0, y0), (x1, y1), color, 1)
        img1 = cv.circle(img1, tuple(pt1), 5, color, -1)
        img2 = cv.circle(img2, tuple(pt2), 5, color, -1)
    return img1, img2


if __name__ == '__main__':

    img1 = cv.imread('C:/Users/karun/OneDrive/Desktop/ad/a.jpg', 0)         
    img2 = cv.imread('C:/Users/karun/OneDrive/Desktop/ad/b.jpg', 0)        

    sift = cv.xfeatures2d.SIFT_create()

   
    kp1, des1 = sift.detectAndCompute(img1, None)
    kp2, des2 = sift.detectAndCompute(img2, None)

  
    FLANN_INDEX_KDTREE = 0
    index_params = dict(algorithm = FLANN_INDEX_KDTREE, trees = 5)
    search_params = dict(checks = 50)

    flann = cv.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(des1, des2, k=2)

    good = []
    pts1 = []
    pts2 = []


    for i, (m,n) in enumerate(matches):
        if m.distance < 0.8*n.distance:
            good.append(m)
            pts1.append(kp1[m.queryIdx].pt)
            pts2.append(kp2[m.trainIdx].pt)

    pts1 = np.int32(pts1)
    pts2 = np.int32(pts2)
    F, mask = cv.findFundamentalMat(pts1, pts2, cv.FM_LMEDS)

  
    pts1 = pts1[mask.ravel() == 1]
    pts2 = pts2[mask.ravel() == 1]

    
    lines1 = cv.computeCorrespondEpilines(pts2.reshape(-1, 1, 2), 2 ,F)
    lines1 = lines1.reshape(-1, 3)
    img5, img6 = drawlines(img1, img2, lines1, pts1, pts2)

   
    lines2 = cv.computeCorrespondEpilines(pts1.reshape(-1, 1, 2), 1, F)
    lines2 = lines2.reshape(-1, 3)
    img3, img4 = drawlines(img2, img1, lines2, pts2, pts1)

    plt.subplot(121), plt.imshow(img5)
    plt.subplot(122), plt.imshow(img3)
    plt.show()
    
import cv2 as cv
import numpy as np
from matplotlib import pyplot as plt

def drawlines(img1, img2, lines, pts1, pts2):
  
    r, c = img1.shape
    img1 = cv.cvtColor(img1, cv.COLOR_GRAY2BGR)
    img2 = cv.cvtColor(img2, cv.COLOR_GRAY2BGR)
    for r, pt1, pt2 in zip(lines, pts1, pts2):
        color = tuple(np.random.randint(0, 255, 3).tolist())
        x0, y0 = round(0), round(-r[0] / r[1])
        x1, y1 = round(c), round(-(r[2] + r[0] * c / r[1]))
        x0,y0,x1,y1 = int(x0),int(y0),int(x1),int(y1)
        img1 = cv.line(img1, (x0, y0), (x1, y1), color, 1)
        img1 = cv.circle(img1, tuple(pt1), 5, color, -1)
        img2 = cv.circle(img2, tuple(pt2), 5, color, -1)
    return img1, img2

def triangulate_points(P1, P2, pts1, pts2):
   
    pts1_reshaped = pts1.T
    pts2_reshaped = pts2.T
    if pts1_reshaped.shape[1] != pts2_reshaped.shape[1]:
        raise ValueError("The number of points in the two sets do not match!")
    points_3d = cv.triangulatePoints(P1, P2, pts1_reshaped, pts2_reshaped)

    points_3d = points_3d.astype(np.float64)

    points_3d /= points_3d[3]
    return points_3d[:3].T

if __name__ == '__main__':
    img1 = cv.imread('C:/Users/karun/OneDrive/Desktop/ad/a.jpg', 0)
    img2 = cv.imread('C:/Users/karun/OneDrive/Desktop/ad/b.jpg', 0)

    sift = cv.SIFT_create()
    kp1, des1 = sift.detectAndCompute(img1, None)
    kp2, des2 = sift.detectAndCompute(img2, None)

    FLANN_INDEX_KDTREE = 0
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)

    flann = cv.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(des1, des2, k=2)

    good = []
    pts1 = []
    pts2 = []

    for i, (m, n) in enumerate(matches):
        if m.distance < 0.8 * n.distance:
            good.append(m)
            pts1.append(kp1[m.queryIdx].pt)
            pts2.append(kp2[m.trainIdx].pt)

    pts1 = np.int32(pts1)
    pts2 = np.int32(pts2)

    F, mask = cv.findFundamentalMat(pts1, pts2, cv.FM_LMEDS)

    pts1 = pts1[mask.ravel() == 1]
    pts2 = pts2[mask.ravel() == 1]

    lines1 = cv.computeCorrespondEpilines(pts2.reshape(-1, 1, 2), 2, F)
    lines1 = lines1.reshape(-1, 3)
    img5, img6 = drawlines(img1, img2, lines1, pts1, pts2)

    lines2 = cv.computeCorrespondEpilines(pts1.reshape(-1, 1, 2), 1, F)
    lines2 = lines2.reshape(-1, 3)
    img3, img4 = drawlines(img2, img1, lines2, pts2, pts1)

    plt.subplot(121), plt.imshow(img5)
    plt.subplot(122), plt.imshow(img3)
    plt.show()

    fx1, fy1, cx1, cy1 = 80, 80, 32, 24
    fx2, fy2, cx2, cy2 = 80, 80, 32, 24

    K1 = np.array([[fx1, 0, cx1], [0, fy1, cy1], [0, 0, 1]])
    K2 = np.array([[fx2, 0, cx2], [0, fy2, cy2], [0, 0, 1]])

    E = K2.T @ F @ K1
    _, R, t, _ = cv.recoverPose(E, pts1, pts2, K1)

    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = np.hstack([R, t])

    points_3d = triangulate_points(P1, P2, pts1, pts2)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(points_3d[:, 0], points_3d[:, 1], points_3d[:, 2])
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    plt.show()