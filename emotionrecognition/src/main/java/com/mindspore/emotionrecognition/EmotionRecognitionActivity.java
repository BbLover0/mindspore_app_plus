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

import android.content.Intent;
import android.content.res.Configuration;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.net.Uri;
import android.os.Bundle;
import android.os.Environment;
import android.provider.MediaStore;
import android.util.Log;
import android.util.Pair;
import android.view.Menu;
import android.view.MenuItem;
import android.view.View;
import android.widget.ImageView;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;
import androidx.appcompat.widget.Toolbar;
import androidx.core.content.FileProvider;

import com.alibaba.android.arouter.facade.annotation.Route;
import com.bumptech.glide.Glide;
import com.google.mlkit.vision.common.InputImage;
import com.google.mlkit.vision.face.Face;
import com.google.mlkit.vision.face.FaceDetection;
import com.google.mlkit.vision.face.FaceDetector;
import com.google.mlkit.vision.face.FaceDetectorOptions;
import com.mindspore.common.config.MSLinkUtils;
import com.mindspore.common.utils.Utils;
import com.mindspore.customview.dialog.NoticeDialog;

import java.io.File;
import java.io.FileNotFoundException;
import java.util.List;

@Route(path = "/emotionrecognition/EmotionRecognitionActivity")
public class EmotionRecognitionActivity extends AppCompatActivity {

    private static final String TAG = "EmotionRecognitionActivity";

    private static final int RC_CHOOSE_PHOTO = 1;
    private static final int RC_CHOOSE_CAMERA = 2;

    private static final String[] EMOTION_LABELS = {
            "愤怒 (Angry)", "厌恶 (Disgust)", "恐惧 (Fear)",
            "开心 (Happy)", "悲伤 (Sad)", "惊讶 (Surprise)", "平静 (Neutral)"
    };

    private static final String[] EMOTION_EMOJIS = {
            "😠", "🤢", "😨", "😊", "😢", "😲", "😐"
    };

    private boolean isHasImage = false;
    private FACSEmotionClassifier facsClassifier;
    private FaceDetector faceDetector;
    private boolean isRunningModel;

    private ImageView imgPreview;
    private Uri imageUri;
    private TextView textHint;
    private TextView textResult;
    private ProgressBar progressBar;

    private Integer maxWidthOfImage;
    private Integer maxHeightOfImage;
    private boolean isLandScape;

    private Bitmap originBitmap;
    private NoticeDialog noticeDialog;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_emotion_recognition);
        this.isLandScape = getResources().getConfiguration().orientation == Configuration.ORIENTATION_LANDSCAPE;
        init();
    }

    private void init() {
        imgPreview = findViewById(R.id.img_origin);
        textHint = findViewById(R.id.tv_image);
        textResult = findViewById(R.id.tv_result);
        progressBar = findViewById(R.id.progress);

        facsClassifier = new FACSEmotionClassifier();

        // 精确模式 + 分类 + 轮廓 + 地标 (133个面部轮廓点 + 关键地标)
        FaceDetectorOptions options = new FaceDetectorOptions.Builder()
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
                .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
                .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
                .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
                .setMinFaceSize(0.1f)
                .build();
        faceDetector = FaceDetection.getClient(options);

        Toolbar mToolbar = findViewById(R.id.emotion_toolbar);
        setSupportActionBar(mToolbar);
        mToolbar.setNavigationOnClickListener(view -> finish());
    }

    @Override
    public boolean onCreateOptionsMenu(Menu menu) {
        getMenuInflater().inflate(R.menu.menu_setting_app, menu);
        return true;
    }

    @Override
    public boolean onOptionsItemSelected(MenuItem item) {
        int itemId = item.getItemId();
        if (itemId == R.id.item_help) {
            showHelpDialog();
        } else if (itemId == R.id.item_more) {
            Utils.openBrowser(this, MSLinkUtils.BASE_URL);
        }
        return super.onOptionsItemSelected(item);
    }

    private void showHelpDialog() {
        noticeDialog = new NoticeDialog(this);
        noticeDialog.setTitleString(getString(R.string.explain_title));
        noticeDialog.setContentString(getString(R.string.explain_emotion_recognition));
        noticeDialog.setYesOnclickListener(() -> noticeDialog.dismiss());
        noticeDialog.show();
    }

    public void onClickPhoto(View view) {
        Intent intentToPickPic = new Intent(Intent.ACTION_PICK, null);
        intentToPickPic.setDataAndType(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, "image/*");
        startActivityForResult(intentToPickPic, RC_CHOOSE_PHOTO);
        textHint.setVisibility(View.GONE);
    }

    public void onClickCamera(View view) {
        openCamera();
        textHint.setVisibility(View.GONE);
    }

    public void onClickRecognize(View view) {
        if (originBitmap == null) {
            Toast.makeText(this, R.string.toast_select_image_first, Toast.LENGTH_SHORT).show();
            return;
        }
        startRecognition();
    }

    private void openCamera() {
        Intent intentToTakePhoto = new Intent(MediaStore.ACTION_IMAGE_CAPTURE);
        String mTempPhotoPath = Environment.getExternalStorageDirectory() + File.separator + "emotion_photo.jpeg";
        File photoFile = new File(mTempPhotoPath);
        imageUri = FileProvider.getUriForFile(this,
                getApplicationContext().getPackageName() + ".fileprovider",
                photoFile);
        intentToTakePhoto.putExtra(MediaStore.EXTRA_OUTPUT, imageUri);
        // Store the actual file path for loading
        startActivityForResult(intentToTakePhoto, RC_CHOOSE_CAMERA);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, @Nullable Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode == RESULT_OK) {
            if (RC_CHOOSE_PHOTO == requestCode) {
                if (null != data && null != data.getData()) {
                    this.imageUri = data.getData();
                    showOriginImage();
                } else {
                    finish();
                }
            } else if (RC_CHOOSE_CAMERA == requestCode) {
                showOriginCamera();
            }
        } else {
            textHint.setVisibility(!isHasImage ? View.VISIBLE : View.GONE);
        }
    }

    private void showOriginImage() {
        Pair<Integer, Integer> targetedSize = this.getTargetSize();
        int targetWidth = targetedSize.first;
        int maxHeight = targetedSize.second;
        originBitmap = BitmapUtils.loadFromPath(this, imageUri, targetWidth, maxHeight);
        if (originBitmap != null) {
            Glide.with(this).load(originBitmap).into(imgPreview);
            isHasImage = true;
            textResult.setText(R.string.hint_click_recognize);
        } else {
            isHasImage = false;
        }
    }

    private void showOriginCamera() {
        try {
            Pair<Integer, Integer> targetedSize = this.getTargetSize();
            int targetWidth = targetedSize.first;
            int maxHeight = targetedSize.second;
            
            // Load from actual file path instead of FileProvider URI
            String filePath = Environment.getExternalStorageDirectory() + File.separator + "emotion_photo.jpeg";
            File photoFile = new File(filePath);
            
            if (photoFile.exists()) {
                originBitmap = BitmapUtils.loadFromPath(this, Uri.fromFile(photoFile), targetWidth, maxHeight);
            } else {
                // Fallback: try to load from the FileProvider URI
                Log.w(TAG, "Photo file not found at: " + filePath + ", trying URI fallback");
                originBitmap = loadBitmapFromUri(imageUri, targetWidth, maxHeight);
            }
        } catch (Exception e) {
            Log.e(TAG, "Error loading camera photo: " + e.getMessage(), e);
        }
        
        if (originBitmap != null) {
            Glide.with(this).load(originBitmap).into(imgPreview);
            isHasImage = true;
            textResult.setText(R.string.hint_click_recognize);
        } else {
            isHasImage = false;
            Toast.makeText(this, "无法加载相机拍摄的照片", Toast.LENGTH_SHORT).show();
            Log.e(TAG, "Failed to load camera bitmap");
        }
    }

    /**
     * Fallback method to load bitmap from URI using InputStream
     */
    private Bitmap loadBitmapFromUri(Uri uri, int targetWidth, int targetHeight) {
        try {
            Bitmap bitmap = BitmapFactory.decodeStream(getContentResolver().openInputStream(uri));
            if (bitmap != null) {
                return BitmapUtils.zoomImage(bitmap, targetWidth, targetHeight);
            }
        } catch (FileNotFoundException e) {
            Log.e(TAG, "File not found for URI: " + uri, e);
        } catch (Exception e) {
            Log.e(TAG, "Error loading bitmap from URI: " + e.getMessage(), e);
        }
        return null;
    }

    private void startRecognition() {
        if (isRunningModel) {
            Toast.makeText(this, R.string.toast_model_running, Toast.LENGTH_SHORT).show();
            return;
        }

        isRunningModel = true;
        progressBar.setVisibility(View.VISIBLE);
        textResult.setText(R.string.recognizing);

        new Thread(() -> {
            // Detect faces in the FULL image
            try {
                InputImage image = InputImage.fromBitmap(originBitmap, 0);
                faceDetector.process(image)
                        .addOnSuccessListener(faces -> {
                            if (faces.isEmpty()) {
                                // 未检测到人脸，尝试全图分析
                                runOnUiThread(() -> {
                                    progressBar.setVisibility(View.INVISIBLE);
                                    isRunningModel = false;
                                    textResult.setText("❌ 未检测到人脸\n请选择包含明显人脸的图片");
                                    Toast.makeText(EmotionRecognitionActivity.this,
                                            "未检测到人脸，请确保图片包含清晰的人脸",
                                            Toast.LENGTH_SHORT).show();
                                });
                            } else {
                                // 处理所有检测到的人脸
                                processAllDetectedFaces(faces);
                            }
                        })
                        .addOnFailureListener(e -> {
                            runOnUiThread(() -> {
                                progressBar.setVisibility(View.INVISIBLE);
                                isRunningModel = false;
                                textResult.setText(R.string.toast_recognize_fail);
                                Toast.makeText(EmotionRecognitionActivity.this,
                                        "人脸检测失败: " + e.getMessage(),
                                        Toast.LENGTH_SHORT).show();
                            });
                        });
            } catch (Exception e) {
                runOnUiThread(() -> {
                    progressBar.setVisibility(View.INVISIBLE);
                    isRunningModel = false;
                    textResult.setText(R.string.toast_recognize_fail);
                    Toast.makeText(EmotionRecognitionActivity.this, 
                            "错误: " + e.getMessage(), 
                            Toast.LENGTH_SHORT).show();
                });
            }
        }).start();
    }

    /**
     * 处理所有检测到的人脸，使用FACS面部动作编码系统进行情感分析
     */
    private void processAllDetectedFaces(List<Face> faces) {
        long startTime = System.currentTimeMillis();
        StringBuilder resultBuilder = new StringBuilder();
        int faceCount = faces.size();

        resultBuilder.append("检测到 ").append(faceCount).append(" 张人脸\n");
        resultBuilder.append("━━━━━━━━━━━━━━━━━━━━\n\n");

        for (int i = 0; i < faceCount; i++) {
            Face face = faces.get(i);
            android.graphics.Rect boundingBox = face.getBoundingBox();

            if (faceCount > 1) {
                resultBuilder.append("【人脸 #").append(i + 1).append("】\n");
            }

            // 使用FACS几何特征分类器进行情感分析
            float[] emotionProbs = facsClassifier.classify(face);

            if (emotionProbs != null) {
                appendEmotionResult(resultBuilder, emotionProbs, faceCount > 1);

                // 显示ML Kit直接分类特征作为参考
                Float smileProb = face.getSmilingProbability();
                Float leftEye = face.getLeftEyeOpenProbability();
                Float rightEye = face.getRightEyeOpenProbability();
                String prefix = faceCount > 1 ? "  " : "";
                resultBuilder.append("\n").append(prefix).append("面部特征参考:\n");
                if (smileProb != null)
                    resultBuilder.append(prefix).append(String.format("  微笑指数: %.1f%%\n", smileProb * 100));
                if (leftEye != null && rightEye != null)
                    resultBuilder.append(prefix).append(String.format("  睁眼程度: %.1f%%\n", (leftEye + rightEye) / 2 * 100));
                resultBuilder.append(prefix).append(String.format("  头部倾斜: X=%.1f° Z=%.1f°\n",
                        face.getHeadEulerAngleX(), face.getHeadEulerAngleZ()));
            } else {
                resultBuilder.append("  ❌ 识别失败\n");
            }

            if (i < faceCount - 1) {
                resultBuilder.append("\n━━━━━━━━━━━━━━━━━━━━\n\n");
            }
        }

        long endTime = System.currentTimeMillis();
        resultBuilder.append("\n\n⏱ 推理时间: ").append(endTime - startTime).append("ms");
        resultBuilder.append("\n📐 分析方式: FACS面部动作编码系统 (133点面部轮廓)");

        String finalResult = resultBuilder.toString();
        runOnUiThread(() -> {
            progressBar.setVisibility(View.INVISIBLE);
            isRunningModel = false;
            textResult.setText(finalResult);
        });
    }

    /**
     * 格式化情感识别结果
     */
    private void appendEmotionResult(StringBuilder sb, float[] probabilities, boolean indented) {
        String prefix = indented ? "  " : "";

        // Find top 3
        int[] topIdx = new int[3];
        float[] topProb = new float[3];
        for (int i = 0; i < 3; i++) { topIdx[i] = -1; topProb[i] = -1; }

        for (int i = 0; i < probabilities.length && i < EMOTION_LABELS.length; i++) {
            for (int j = 0; j < 3; j++) {
                if (probabilities[i] > topProb[j]) {
                    for (int k = 2; k > j; k--) {
                        topIdx[k] = topIdx[k - 1];
                        topProb[k] = topProb[k - 1];
                    }
                    topIdx[j] = i;
                    topProb[j] = probabilities[i];
                    break;
                }
            }
        }

        if (topIdx[0] >= 0) {
            sb.append(prefix).append(getString(R.string.result_emotion))
                    .append(EMOTION_EMOJIS[topIdx[0]]).append(" ")
                    .append(EMOTION_LABELS[topIdx[0]]).append("\n");
            sb.append(prefix).append(getString(R.string.result_confidence))
                    .append(String.format("%.2f%%", topProb[0] * 100)).append("\n\n");

            sb.append(prefix).append("其他可能性:\n");
            for (int i = 1; i < 3 && topIdx[i] >= 0; i++) {
                sb.append(prefix).append(String.format("  • %s %s: %.2f%%\n",
                        EMOTION_EMOJIS[topIdx[i]],
                        EMOTION_LABELS[topIdx[i]],
                        topProb[i] * 100));
            }
        }
    }

    // Returns max width of image.
    private Integer getMaxWidthOfImage() {
        if (this.maxWidthOfImage == null) {
            if (this.isLandScape) {
                this.maxWidthOfImage = ((View) this.imgPreview.getParent()).getHeight();
            } else {
                this.maxWidthOfImage = ((View) this.imgPreview.getParent()).getWidth();
            }
        }
        return this.maxWidthOfImage;
    }

    // Returns max height of image.
    private Integer getMaxHeightOfImage() {
        if (this.maxHeightOfImage == null) {
            if (this.isLandScape) {
                this.maxHeightOfImage = ((View) this.imgPreview.getParent()).getWidth();
            } else {
                this.maxHeightOfImage = ((View) this.imgPreview.getParent()).getHeight();
            }
        }
        return this.maxHeightOfImage;
    }

    // Gets the targeted size(width / height).
    private Pair<Integer, Integer> getTargetSize() {
        Integer targetWidth;
        Integer targetHeight;
        Integer maxWidth = this.getMaxWidthOfImage();
        Integer maxHeight = this.getMaxHeightOfImage();
        targetWidth = this.isLandScape ? maxHeight : maxWidth;
        targetHeight = this.isLandScape ? maxWidth : maxHeight;
        Log.i(TAG, "height:" + targetHeight + ",width:" + targetWidth);
        return new Pair<>(targetWidth, targetHeight);
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (faceDetector != null) {
            try {
                faceDetector.close();
            } catch (Exception e) {
                Log.e(TAG, "Error closing face detector", e);
            }
        }
    }
}
