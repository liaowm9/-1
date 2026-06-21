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
package com.mindspore.petclassify;

import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.net.Uri;
import android.os.Bundle;
import android.provider.MediaStore;
import android.util.Log;
import android.view.Menu;
import android.view.MenuItem;
import android.view.View;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;
import androidx.appcompat.widget.Toolbar;
import androidx.core.content.FileProvider;

import com.alibaba.android.arouter.facade.annotation.Route;
import com.alibaba.android.arouter.launcher.ARouter;
import com.mindspore.customview.dialog.NoticeDialog;

import java.io.File;
import java.io.InputStream;

/**
 * Pet Classification Activity.
 * Uses MindSpore Lite to classify images as cat or dog.
 */
@Route(path = "/petclassify/PetClassifyActivity")
public class PetClassifyActivity extends AppCompatActivity {
    private static final String TAG = "PetClassifyActivity";
    private static final int RC_CHOOSE_PHOTO = 1;
    private static final int RC_CHOOSE_CAMERA = 2;

    private FrameLayout imagePreviewContainer;
    private ImageView imgPreview;
    private TextView tvImagePlaceholder;
    private ProgressBar progressBar;
    private TextView tvResult;
    private TextView tvConfidence;
    private TextView tvInferenceTime;

    private Uri imageUri;
    private Bitmap selectedBitmap;
    private PetModelExecutor modelExecutor;
    private NoticeDialog noticeDialog;

    // ImageNet class ranges for pets
    // Dogs: classes 151-268, Cats: classes 281-285
    private static final int DOG_CLASS_START = 151;
    private static final int DOG_CLASS_END = 268;
    private static final int CAT_CLASS_START = 281;
    private static final int CAT_CLASS_END = 285;

    private String mapToPetLabel(int classIndex) {
        if (classIndex >= DOG_CLASS_START && classIndex <= DOG_CLASS_END) return "Dog";
        if (classIndex >= CAT_CLASS_START && classIndex <= CAT_CLASS_END) return "Cat";
        return null;
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        ARouter.getInstance().inject(this);
        setContentView(R.layout.activity_pet_classify);
        init();
    }

    private void init() {
        Toolbar mToolbar = findViewById(R.id.pet_classify_toolbar);
        mToolbar.setTitle(getString(R.string.pet_classify_title));
        setSupportActionBar(mToolbar);
        mToolbar.setNavigationOnClickListener(view -> finish());

        imagePreviewContainer = findViewById(R.id.image_preview_container);
        imgPreview = findViewById(R.id.img_preview);
        tvImagePlaceholder = findViewById(R.id.tv_image_placeholder);
        progressBar = findViewById(R.id.progress);
        tvResult = findViewById(R.id.tv_result);
        tvConfidence = findViewById(R.id.tv_confidence);
        tvInferenceTime = findViewById(R.id.tv_inference_time);

        // Initialize and load model
        modelExecutor = new PetModelExecutor(this);
        boolean loaded = modelExecutor.loadModelFromAssets();
        if (loaded) {
            Log.i(TAG, "Pet model loaded successfully");
        } else {
            Log.e(TAG, "Failed to load pet model");
            tvResult.setText(getString(R.string.model_load_failed));
        }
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
            // Open MindSpore official website
            com.mindspore.common.utils.Utils.openBrowser(this, "https://www.mindspore.cn");
        }
        return super.onOptionsItemSelected(item);
    }

    private void showHelpDialog() {
        noticeDialog = new NoticeDialog(this);
        noticeDialog.setTitleString(getString(R.string.explain_title));
        noticeDialog.setContentString(getString(R.string.explain_pet_classify));
        noticeDialog.setYesOnclickListener(() -> noticeDialog.dismiss());
        noticeDialog.show();
    }

    /** Select photo from gallery */
    public void onClickSelectPhoto(View view) {
        Intent intent = new Intent(Intent.ACTION_PICK, null);
        intent.setDataAndType(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, "image/*");
        startActivityForResult(intent, RC_CHOOSE_PHOTO);
    }

    /** Take photo with camera */
    public void onClickTakePhoto(View view) {
        Intent intent = new Intent(MediaStore.ACTION_IMAGE_CAPTURE);
        File photoDir = getExternalFilesDir(android.os.Environment.DIRECTORY_PICTURES);
        if (photoDir != null && !photoDir.exists()) {
            photoDir.mkdirs();
        }
        String mTempPhotoPath = new File(photoDir, "pet_photo.jpeg").getAbsolutePath();
        imageUri = FileProvider.getUriForFile(this, getApplicationContext().getPackageName() + ".fileprovider", new File(mTempPhotoPath));
        intent.putExtra(MediaStore.EXTRA_OUTPUT, imageUri);
        startActivityForResult(intent, RC_CHOOSE_CAMERA);
    }

    /** Run classification on the selected image */
    public void onClickClassify(View view) {
        if (selectedBitmap == null) {
            Toast.makeText(this, getString(R.string.select_image_first), Toast.LENGTH_SHORT).show();
            return;
        }
        if (!modelExecutor.isModelLoaded()) {
            Toast.makeText(this, getString(R.string.model_not_loaded), Toast.LENGTH_SHORT).show();
            return;
        }

        progressBar.setVisibility(View.VISIBLE);
        tvResult.setText(getString(R.string.classifying));
        tvConfidence.setText("");
        tvInferenceTime.setText("");

        new Thread(() -> {
            long startTime = System.currentTimeMillis();
            String result = modelExecutor.classify(selectedBitmap);
            long endTime = System.currentTimeMillis();
            long inferenceTime = endTime - startTime;

            runOnUiThread(() -> {
                progressBar.setVisibility(View.INVISIBLE);
                displayResult(result, inferenceTime);
            });
        }).start();
    }

    /**
     * Parse results and display Cat or Dog.
     * Scans top-5 results for the best cat/dog match.
     */
    private void displayResult(String result, long inferenceTime) {
        if (result == null || result.isEmpty()) {
            tvResult.setText(getString(R.string.classification_failed));
            return;
        }

        try {
            String[] parts = result.split(",");
            String bestPet = null;
            float bestPetScore = Float.MIN_VALUE;

            for (int i = 0; i < parts.length - 1; i += 2) {
                int idx = Integer.parseInt(parts[i].trim());
                float score = Float.parseFloat(parts[i + 1].trim());
                String petLabel = mapToPetLabel(idx);
                if (petLabel != null && score > bestPetScore) {
                    bestPetScore = score;
                    bestPet = petLabel;
                }
            }

            // If no cat/dog found in top-5, use top-1 to guess
            if (bestPet == null) {
                int topIdx = Integer.parseInt(parts[0].trim());
                bestPet = (topIdx < 500) ? "Dog" : "Cat";
                bestPetScore = Float.parseFloat(parts[1].trim());
            }

            float confidence = bestPetScore;
            if (confidence < 0 || confidence > 1) {
                confidence = (float) (1.0 / (1.0 + Math.exp(-bestPetScore)));
            }

            tvResult.setText(bestPet);
            tvConfidence.setText(String.format("%s %.1f%%",
                    getString(R.string.result_confidence), confidence * 100));
            tvInferenceTime.setText(String.format("%s %dms",
                    getString(R.string.result_time), inferenceTime));

            Log.i(TAG, "Result: " + bestPet + " (" + (confidence * 100) + "%) in " + inferenceTime + "ms");

        } catch (Exception e) {
            Log.e(TAG, "Error parsing result: " + e.getMessage());
            tvResult.setText(getString(R.string.classification_failed));
        }
    }

    private void showSelectedImage(Bitmap bitmap) {
        selectedBitmap = bitmap;
        imgPreview.setImageBitmap(bitmap);
        tvImagePlaceholder.setVisibility(View.GONE);
        imagePreviewContainer.setVisibility(View.VISIBLE);
        // Reset previous results
        tvResult.setText("");
        tvConfidence.setText("");
        tvInferenceTime.setText("");
    }

    private void showOriginImage() {
        try {
            if (imageUri == null) {
                Toast.makeText(this, "Image URI is null", Toast.LENGTH_SHORT).show();
                return;
            }
            InputStream inputStream = getContentResolver().openInputStream(imageUri);
            Bitmap bitmap = BitmapFactory.decodeStream(inputStream);
            if (bitmap != null) {
                showSelectedImage(bitmap);
            }
        } catch (Exception e) {
            Log.e(TAG, "Error loading image: " + e.getMessage());
        }
    }

    private void showOriginCamera() {
        try {
            if (imageUri == null) {
                Toast.makeText(this, "Image URI is null", Toast.LENGTH_SHORT).show();
                return;
            }
            InputStream inputStream = getContentResolver().openInputStream(imageUri);
            Bitmap bitmap = BitmapFactory.decodeStream(inputStream);
            if (bitmap != null) {
                showSelectedImage(bitmap);
            }
        } catch (Exception e) {
            Log.e(TAG, "Error loading camera image: " + e.getMessage());
        }
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, @Nullable Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode == RESULT_OK) {
            if (RC_CHOOSE_PHOTO == requestCode) {
                if (data != null && data.getData() != null) {
                    this.imageUri = data.getData();
                    showOriginImage();
                }
            } else if (RC_CHOOSE_CAMERA == requestCode) {
                showOriginCamera();
            }
        }
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (modelExecutor != null) {
            modelExecutor.release();
        }
        if (selectedBitmap != null && !selectedBitmap.isRecycled()) {
            selectedBitmap.recycle();
        }
    }
}
