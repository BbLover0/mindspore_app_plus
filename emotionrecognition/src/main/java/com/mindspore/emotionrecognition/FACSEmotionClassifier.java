/**
 * Copyright 2021 Huawei Technologies Co., Ltd
 * <p>
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * <p>
 * http://www.apache.org/licenses/LICENSE-2.0
 * <p>
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.mindspore.emotionrecognition;

import android.graphics.PointF;
import android.util.Log;

import com.google.mlkit.vision.face.Face;
import com.google.mlkit.vision.face.FaceContour;
import com.google.mlkit.vision.face.FaceLandmark;

import java.util.List;

/**
 * FACS (Facial Action Coding System) based emotion classifier.
 * Uses ML Kit face contour points (133 points) and landmarks to compute
 * Action Unit-like features and map them to 7 basic emotions.
 *
 * Emotions: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral
 *
 * Reference: Ekman & Friesen's FACS system maps specific muscle movements (Action Units)
 * to emotions. We approximate AUs from geometric face features.
 */
public class FACSEmotionClassifier {

    private static final String TAG = "FACSEmotionClassifier";
    private static final int NUM_EMOTIONS = 7;

    // Emotion indices
    public static final int ANGRY = 0;
    public static final int DISGUST = 1;
    public static final int FEAR = 2;
    public static final int HAPPY = 3;
    public static final int SAD = 4;
    public static final int SURPRISE = 5;
    public static final int NEUTRAL = 6;

    /**
     * Classify emotion from ML Kit Face object using geometric features.
     * Returns probability array for 7 emotions normalized to sum to 1.0.
     */
    public float[] classify(Face face) {
        float[] emotions = new float[NUM_EMOTIONS];

        // --- ML Kit direct classification features ---
        Float smileProb = face.getSmilingProbability();
        Float leftEyeOpenProb = face.getLeftEyeOpenProbability();
        Float rightEyeOpenProb = face.getRightEyeOpenProbability();
        float headTiltX = face.getHeadEulerAngleX(); // pitch (up/down)
        float headTiltY = face.getHeadEulerAngleY(); // yaw (left/right)
        float headTiltZ = face.getHeadEulerAngleZ(); // roll (tilt)

        float smile = (smileProb != null) ? smileProb : 0.5f;
        float leftEyeOpen = (leftEyeOpenProb != null) ? leftEyeOpenProb : 0.5f;
        float rightEyeOpen = (rightEyeOpenProb != null) ? rightEyeOpenProb : 0.5f;
        float eyeOpen = (leftEyeOpen + rightEyeOpen) / 2.0f;

        // --- Geometric features from contours ---
        float mouthOpenness = computeMouthOpenness(face);
        float mouthWidth = computeMouthWidth(face);
        float mouthCurvature = computeMouthCurvature(face);
        float browHeight = computeBrowHeight(face);
        float eyeAspectRatio = computeEyeAspectRatio(face);
        float faceHeight = computeFaceHeight(face);
        float browFurrow = computeBrowFurrow(face);

        // Normalize geometric features to face size
        float normMouthOpen = (faceHeight > 0) ? mouthOpenness / faceHeight : 0;
        float normMouthWidth = (faceHeight > 0) ? mouthWidth / faceHeight : 0;
        float normBrowHeight = (faceHeight > 0) ? browHeight / faceHeight : 0;

        Log.d(TAG, String.format(
                "Features: smile=%.2f, eyeOpen=%.2f, mouthOpen=%.3f, mouthWidth=%.3f, " +
                "mouthCurve=%.3f, browH=%.3f, eyeAR=%.3f, browFurrow=%.3f, tiltX=%.1f",
                smile, eyeOpen, normMouthOpen, normMouthWidth,
                mouthCurvature, normBrowHeight, eyeAspectRatio, browFurrow, headTiltX));

        // ============================================================
        // FACS-inspired emotion scoring
        // Each emotion is scored based on combinations of Action Units
        // ============================================================

        // --- HAPPY (AU6+AU12): Cheek raise + Lip corner puller ---
        // Primary signal: high smile probability
        // Secondary: mouth corners raised (positive curvature), eyes slightly squinted
        emotions[HAPPY] = smile * 0.55f
                + Math.max(0, mouthCurvature) * 0.15f
                + (normMouthWidth > 0.35f ? 0.1f : 0.0f)
                + (eyeOpen < 0.7f && smile > 0.5f ? 0.1f : 0.0f) // squinted eyes during smile
                + (normMouthOpen > 0.02f && smile > 0.3f ? 0.05f : 0.0f);

        // --- SURPRISE (AU1+AU2+AU5+AU26): Brow raise + Upper lid raise + Jaw drop ---
        // Primary: eyes wide open + mouth open
        // Secondary: brows raised
        float surpriseEye = Math.max(0, (eyeOpen - 0.7f) * 2.5f); // eyes wider than normal
        float surpriseMouth = Math.min(1.0f, normMouthOpen * 8.0f); // mouth open
        float surpriseBrow = Math.max(0, (normBrowHeight - 0.15f) * 3.0f); // brows up
        emotions[SURPRISE] = surpriseEye * 0.3f
                + surpriseMouth * 0.3f
                + surpriseBrow * 0.15f
                + (eyeAspectRatio > 0.35f ? 0.1f : 0.0f)
                + (1.0f - smile) * 0.05f;

        // --- SAD (AU1+AU4+AU15): Inner brow raise + Brow lower + Lip corner depressor ---
        // Primary: not smiling, mouth corners down
        // Secondary: brow inner corners raised, head tilted down
        float sadMouth = Math.max(0, -mouthCurvature) * 0.4f; // mouth corners down
        float sadBrow = browFurrow * 0.15f;
        emotions[SAD] = (1.0f - smile) * 0.3f
                + sadMouth
                + sadBrow
                + (eyeOpen < 0.5f ? 0.1f : 0.0f) // half-closed eyes
                + (headTiltX > 10 ? 0.05f : 0.0f); // head down

        // --- ANGRY (AU4+AU5+AU7+AU23): Brow lower + Lid tighten + Lip tighten ---
        // Primary: not smiling, brows furrowed, tight lips
        // Secondary: eyes intense (open but tense), head slightly forward
        float angryBrow = browFurrow * 0.2f;
        emotions[ANGRY] = (1.0f - smile) * 0.25f
                + angryBrow
                + (normMouthOpen < 0.02f ? 0.1f : 0.0f) // tight lips
                + (normMouthWidth < 0.3f ? 0.05f : 0.0f) // compressed mouth
                + (headTiltX < -5 ? 0.05f : 0.0f) // head forward/down
                + (Math.abs(headTiltZ) > 5 ? 0.02f : 0.0f);

        // --- FEAR (AU1+AU2+AU4+AU5+AU20): Brow raise+lower + Eye widen + Lip stretch ---
        // Primary: wide eyes + tense mouth, different from surprise (more tense, less open)
        // Secondary: brows raised and drawn together
        emotions[FEAR] = (1.0f - smile) * 0.2f
                + (eyeOpen > 0.8f ? 0.15f : 0.0f) // wide eyes
                + Math.max(0, browFurrow) * 0.1f
                + (normMouthWidth > 0.35f && normMouthOpen < 0.05f ? 0.15f : 0.0f) // stretched tight lips
                + (Math.abs(headTiltZ) > 10 ? 0.05f : 0.0f) // head tilt (avoidance)
                + surpriseBrow * 0.05f;

        // --- DISGUST (AU9+AU15+AU25): Nose wrinkle + Lip corner depress + Lips part ---
        // Primary: not smiling, mouth slightly open with corners down
        // Secondary: nose area compressed, one side of mouth might be higher
        emotions[DISGUST] = (1.0f - smile) * 0.2f
                + sadMouth * 0.4f
                + (normMouthOpen > 0.01f && normMouthOpen < 0.05f ? 0.1f : 0.0f) // slightly open
                + (eyeOpen < 0.6f ? 0.05f : 0.0f) // eyes narrowed
                + (Math.abs(mouthCurvature) > 0.3f ? 0.05f : 0.0f); // asymmetric mouth

        // --- NEUTRAL (no strong AUs): Baseline face ---
        // Primary: moderate smile, normal eye opening, relaxed features
        // Penalty for any strong expression signal
        float expressiveness = Math.abs(smile - 0.3f) + Math.abs(eyeOpen - 0.7f)
                + normMouthOpen * 3.0f + Math.abs(mouthCurvature) + browFurrow;
        emotions[NEUTRAL] = Math.max(0.05f, 0.6f - expressiveness * 0.35f);

        // ============================================================
        // Normalize to probability distribution
        // ============================================================
        float sum = 0;
        for (int i = 0; i < NUM_EMOTIONS; i++) {
            emotions[i] = Math.max(0, emotions[i]);
            sum += emotions[i];
        }
        if (sum > 0) {
            for (int i = 0; i < NUM_EMOTIONS; i++) {
                emotions[i] /= sum;
            }
        } else {
            emotions[NEUTRAL] = 1.0f;
        }

        return emotions;
    }

    // ================================================================
    // Geometric feature computation from ML Kit contours
    // ================================================================

    /**
     * Compute mouth openness from upper and lower lip contours.
     * Returns the average vertical distance between upper lip bottom and lower lip top.
     */
    private float computeMouthOpenness(Face face) {
        FaceContour upperLipBottom = face.getContour(FaceContour.UPPER_LIP_BOTTOM);
        FaceContour lowerLipTop = face.getContour(FaceContour.LOWER_LIP_TOP);

        if (upperLipBottom == null || lowerLipTop == null) {
            // Fallback: use landmarks
            return computeMouthOpennessFromLandmarks(face);
        }

        List<PointF> upperPoints = upperLipBottom.getPoints();
        List<PointF> lowerPoints = lowerLipTop.getPoints();

        // Compute average vertical distance at the center region
        float totalDist = 0;
        int count = 0;
        int centerStart = Math.max(0, upperPoints.size() / 3);
        int centerEnd = Math.min(upperPoints.size(), upperPoints.size() * 2 / 3);

        for (int i = centerStart; i < centerEnd && i < lowerPoints.size(); i++) {
            totalDist += Math.abs(lowerPoints.get(i).y - upperPoints.get(i).y);
            count++;
        }

        return count > 0 ? totalDist / count : 0;
    }

    private float computeMouthOpennessFromLandmarks(Face face) {
        FaceLandmark mouthBottom = face.getLandmark(FaceLandmark.MOUTH_BOTTOM);
        FaceLandmark mouthLeft = face.getLandmark(FaceLandmark.MOUTH_LEFT);
        FaceLandmark mouthRight = face.getLandmark(FaceLandmark.MOUTH_RIGHT);

        if (mouthBottom == null || mouthLeft == null || mouthRight == null) {
            return 0;
        }

        // Estimate mouth center top from left-right midpoint
        float mouthTopY = (mouthLeft.getPosition().y + mouthRight.getPosition().y) / 2.0f;
        return Math.max(0, mouthBottom.getPosition().y - mouthTopY);
    }

    /**
     * Compute mouth width from lip contours or landmarks.
     */
    private float computeMouthWidth(Face face) {
        FaceContour upperLipTop = face.getContour(FaceContour.UPPER_LIP_TOP);
        if (upperLipTop != null) {
            List<PointF> points = upperLipTop.getPoints();
            if (points.size() >= 2) {
                PointF left = points.get(0);
                PointF right = points.get(points.size() - 1);
                return distance(left, right);
            }
        }

        // Fallback to landmarks
        FaceLandmark mouthLeft = face.getLandmark(FaceLandmark.MOUTH_LEFT);
        FaceLandmark mouthRight = face.getLandmark(FaceLandmark.MOUTH_RIGHT);
        if (mouthLeft != null && mouthRight != null) {
            return distance(mouthLeft.getPosition(), mouthRight.getPosition());
        }
        return 0;
    }

    /**
     * Compute mouth curvature (positive = smile, negative = frown).
     * Measures if mouth corners are above or below the mouth center line.
     */
    private float computeMouthCurvature(Face face) {
        FaceContour upperLipTop = face.getContour(FaceContour.UPPER_LIP_TOP);
        if (upperLipTop != null) {
            List<PointF> points = upperLipTop.getPoints();
            if (points.size() >= 3) {
                PointF leftCorner = points.get(0);
                PointF rightCorner = points.get(points.size() - 1);
                PointF center = points.get(points.size() / 2);

                // Corners midpoint Y vs center Y (negative Y = higher on screen)
                float cornersAvgY = (leftCorner.y + rightCorner.y) / 2.0f;
                // If center is below corners → smile (positive curvature)
                // If center is above corners → frown (negative curvature)
                return (center.y - cornersAvgY) / Math.max(1, distance(leftCorner, rightCorner));
            }
        }

        // Fallback: use smile probability
        Float smileProb = face.getSmilingProbability();
        return (smileProb != null) ? (smileProb - 0.5f) : 0;
    }

    /**
     * Compute average eyebrow height above eyes (higher = raised brows).
     */
    private float computeBrowHeight(Face face) {
        float totalHeight = 0;
        int count = 0;

        // Left eyebrow
        FaceContour leftBrowBottom = face.getContour(FaceContour.LEFT_EYEBROW_BOTTOM);
        FaceContour leftEye = face.getContour(FaceContour.LEFT_EYE);
        if (leftBrowBottom != null && leftEye != null) {
            PointF browCenter = getContourCenter(leftBrowBottom.getPoints());
            PointF eyeCenter = getContourCenter(leftEye.getPoints());
            totalHeight += Math.abs(eyeCenter.y - browCenter.y); // brow is above eye (lower Y)
            count++;
        }

        // Right eyebrow
        FaceContour rightBrowBottom = face.getContour(FaceContour.RIGHT_EYEBROW_BOTTOM);
        FaceContour rightEye = face.getContour(FaceContour.RIGHT_EYE);
        if (rightBrowBottom != null && rightEye != null) {
            PointF browCenter = getContourCenter(rightBrowBottom.getPoints());
            PointF eyeCenter = getContourCenter(rightEye.getPoints());
            totalHeight += Math.abs(eyeCenter.y - browCenter.y);
            count++;
        }

        return count > 0 ? totalHeight / count : 0;
    }

    /**
     * Compute eye aspect ratio (height/width). Higher = more open eye.
     */
    private float computeEyeAspectRatio(Face face) {
        float totalRatio = 0;
        int count = 0;

        FaceContour leftEye = face.getContour(FaceContour.LEFT_EYE);
        if (leftEye != null) {
            float ratio = computeContourAspectRatio(leftEye.getPoints());
            if (ratio > 0) { totalRatio += ratio; count++; }
        }

        FaceContour rightEye = face.getContour(FaceContour.RIGHT_EYE);
        if (rightEye != null) {
            float ratio = computeContourAspectRatio(rightEye.getPoints());
            if (ratio > 0) { totalRatio += ratio; count++; }
        }

        if (count > 0) return totalRatio / count;

        // Fallback to eye open probability
        Float leftOpen = face.getLeftEyeOpenProbability();
        Float rightOpen = face.getRightEyeOpenProbability();
        float eyeOpen = 0.5f;
        if (leftOpen != null && rightOpen != null) eyeOpen = (leftOpen + rightOpen) / 2.0f;
        else if (leftOpen != null) eyeOpen = leftOpen;
        else if (rightOpen != null) eyeOpen = rightOpen;
        return eyeOpen * 0.4f; // approximate aspect ratio from probability
    }

    /**
     * Compute face height from face contour.
     */
    private float computeFaceHeight(Face face) {
        FaceContour faceContour = face.getContour(FaceContour.FACE);
        if (faceContour != null) {
            List<PointF> points = faceContour.getPoints();
            float minY = Float.MAX_VALUE, maxY = Float.MIN_VALUE;
            for (PointF p : points) {
                if (p.y < minY) minY = p.y;
                if (p.y > maxY) maxY = p.y;
            }
            return maxY - minY;
        }

        // Fallback to bounding box
        return face.getBoundingBox().height();
    }

    /**
     * Compute brow furrow (how much the brows are drawn together).
     * Higher value = more furrowed/tense brows.
     */
    private float computeBrowFurrow(Face face) {
        FaceContour leftBrowTop = face.getContour(FaceContour.LEFT_EYEBROW_TOP);
        FaceContour rightBrowTop = face.getContour(FaceContour.RIGHT_EYEBROW_TOP);

        if (leftBrowTop == null || rightBrowTop == null) {
            return 0;
        }

        // Get inner endpoints of brows (closest to nose bridge)
        List<PointF> leftPoints = leftBrowTop.getPoints();
        List<PointF> rightPoints = rightBrowTop.getPoints();

        if (leftPoints.isEmpty() || rightPoints.isEmpty()) return 0;

        // Inner brow points (last point of left brow, first point of right brow)
        PointF leftInner = leftPoints.get(leftPoints.size() - 1);
        PointF rightInner = rightPoints.get(0);

        // Distance between inner brow endpoints
        float browGap = distance(leftInner, rightInner);

        // Normalize by face width
        float faceWidth = face.getBoundingBox().width();
        if (faceWidth <= 0) return 0;

        float normalizedGap = browGap / faceWidth;

        // Smaller gap = more furrowed. Typical relaxed gap ~0.15-0.20 of face width
        // Return furrow intensity: higher when gap is smaller
        return Math.max(0, 0.20f - normalizedGap) * 5.0f;
    }

    // ================================================================
    // Helper methods
    // ================================================================

    private PointF getContourCenter(List<PointF> points) {
        float sumX = 0, sumY = 0;
        for (PointF p : points) {
            sumX += p.x;
            sumY += p.y;
        }
        return new PointF(sumX / points.size(), sumY / points.size());
    }

    private float computeContourAspectRatio(List<PointF> points) {
        if (points.size() < 4) return 0;

        float minX = Float.MAX_VALUE, maxX = Float.MIN_VALUE;
        float minY = Float.MAX_VALUE, maxY = Float.MIN_VALUE;
        for (PointF p : points) {
            if (p.x < minX) minX = p.x;
            if (p.x > maxX) maxX = p.x;
            if (p.y < minY) minY = p.y;
            if (p.y > maxY) maxY = p.y;
        }
        float width = maxX - minX;
        float height = maxY - minY;
        return width > 0 ? height / width : 0;
    }

    private float distance(PointF a, PointF b) {
        float dx = a.x - b.x;
        float dy = a.y - b.y;
        return (float) Math.sqrt(dx * dx + dy * dy);
    }
}
