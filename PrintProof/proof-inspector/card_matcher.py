# -*- coding: utf-8 -*-
"""在大版照片中尋找卡片 (不依賴 GUI,可單獨測試)。"""
import cv2
import numpy as np

RATIO = 0.7            # Lowe's ratio test
MIN_INLIERS = 12       # RANSAC 內點下限,只做初篩
MIN_SIMILARITY = 0.8   # 對位後與原圖的相關係數,最終判斷依據


def _similarity(a, b):
    """模糊後的 zero-mean NCC,降低對焦、亮度差異的影響。"""
    a = cv2.GaussianBlur(a, (0, 0), 3).astype(np.float64)
    b = cv2.GaussianBlur(b, (0, 0), 3).astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denom) if denom > 1e-6 else 0.0


class SheetMatcher:
    """每張大版建立一次;大圖的 SIFT 特徵與 FLANN index 供所有卡片共用。"""

    def __init__(self, sheet_bgr):
        self.gray = cv2.cvtColor(sheet_bgr, cv2.COLOR_BGR2GRAY)
        self.sift = cv2.SIFT_create()
        self.kp, des = self.sift.detectAndCompute(self.gray, None)
        self.flann = None
        if des is not None and len(self.kp) >= 2:
            self.flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
            self.flann.add([des])
            self.flann.train()

    def locate(self, card_bgr):
        """回傳 (是否找到, 四個角點 or None, 內點數, 相似度)。"""
        card = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2GRAY)
        kp, des = self.sift.detectAndCompute(card, None)
        if self.flann is None or des is None:
            return False, None, 0, 0.0

        good = [p[0] for p in self.flann.knnMatch(des, k=2)
                if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
        if len(good) < MIN_INLIERS:
            return False, None, len(good), 0.0

        src = np.float32([kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([self.kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        M, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if M is None:   # 點共線等退化情況
            return False, None, 0, 0.0
        inliers = int(mask.sum())
        if inliers < MIN_INLIERS:
            return False, None, inliers, 0.0

        h, w = card.shape
        corners = np.float32([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]]).reshape(-1, 1, 2)
        quad = cv2.perspectiveTransform(corners, M)
        if not np.isfinite(quad).all() or not cv2.isContourConvex(quad):
            return False, None, inliers, 0.0

        # 把大圖上的區域拉正回卡片大小,直接和原圖比內容
        warped = cv2.warpPerspective(self.gray, M, (w, h),
                                     flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        score = _similarity(card, warped)
        return score >= MIN_SIMILARITY, quad, inliers, score
