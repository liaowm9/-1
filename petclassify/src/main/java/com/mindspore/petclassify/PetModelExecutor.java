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

import android.content.Context;
import android.graphics.Bitmap;
import android.util.Log;

import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * Pet classification model executor using MindSpore Lite.
 * Classifies images as cat or dog using the pet.ms model.
 */
public class PetModelExecutor {
    private static final String TAG = "PetModelExecutor";
    private static final int INPUT_IMAGE_SIZE = 224;
    private static final String MODEL_PATH = "model/pet.ms";

    static {
        try {
            System.loadLibrary("pet-classify-MS");
            Log.i(TAG, "load libpet-classify-MS.so successfully.");
        } catch (UnsatisfiedLinkError e) {
            Log.e(TAG, "UnsatisfiedLinkError: " + e.getMessage());
        }
    }

    private long netEnv = 0;
    private final Context mContext;
    private boolean isModelLoaded = false;

    public PetModelExecutor(Context context) {
        this.mContext = context;
    }

    // JNI native methods
    public native long loadModel(ByteBuffer modelBuffer, int numThread);
    public native String runNet(long netEnv, ByteBuffer inputData, int dataSize);
    public native boolean unloadModel(long netEnv);

    /**
     * Load the pet classification model from assets.
     * @return true if loaded successfully
     */
    public boolean loadModelFromAssets() {
        ByteBuffer buffer = loadModelFile(MODEL_PATH);
        if (buffer == null) {
            Log.e(TAG, "Failed to load model file");
            return false;
        }
        netEnv = loadModel(buffer, 2);
        isModelLoaded = (netEnv != 0);
        if (isModelLoaded) {
            Log.i(TAG, "Pet model loaded successfully");
        } else {
            Log.e(TAG, "Failed to create MindSpore session");
        }
        return isModelLoaded;
    }

    /**
     * Run inference on the given bitmap image.
     * @param bitmap input image
     * @return classification result string "classIndex,score,classIndex,score,..."
     */
    public String classify(Bitmap bitmap) {
        if (!isModelLoaded) {
            Log.e(TAG, "Model not loaded");
            return "";
        }

        // Preprocess: resize to 224x224 and normalize
        ByteBuffer inputBuffer = preprocessImage(bitmap);
        int dataSize = INPUT_IMAGE_SIZE * INPUT_IMAGE_SIZE * 3;

        return runNet(netEnv, inputBuffer, dataSize);
    }

    /**
     * Preprocess image: resize to 224x224, convert to float, normalize with ImageNet mean/std.
     */
    private ByteBuffer preprocessImage(Bitmap bitmap) {
        Bitmap resizedBitmap = Bitmap.createScaledBitmap(bitmap, INPUT_IMAGE_SIZE, INPUT_IMAGE_SIZE, true);

        // Allocate buffer for float data: 224 * 224 * 3 channels * 4 bytes per float
        ByteBuffer inputBuffer = ByteBuffer.allocateDirect(INPUT_IMAGE_SIZE * INPUT_IMAGE_SIZE * 3 * 4);
        inputBuffer.order(ByteOrder.nativeOrder());

        int[] intValues = new int[INPUT_IMAGE_SIZE * INPUT_IMAGE_SIZE];
        resizedBitmap.getPixels(intValues, 0, INPUT_IMAGE_SIZE, 0, 0, INPUT_IMAGE_SIZE, INPUT_IMAGE_SIZE);

        // ImageNet normalization parameters
        float[] mean = {0.485f, 0.456f, 0.406f};
        float[] std = {0.229f, 0.224f, 0.225f};

        int pixel = 0;
        for (int y = 0; y < INPUT_IMAGE_SIZE; y++) {
            for (int x = 0; x < INPUT_IMAGE_SIZE; x++) {
                int value = intValues[pixel++];
                float r = (((value >> 16) & 0xFF) / 255.0f - mean[0]) / std[0];
                float g = (((value >> 8) & 0xFF) / 255.0f - mean[1]) / std[1];
                float b = ((value & 0xFF) / 255.0f - mean[2]) / std[2];
                inputBuffer.putFloat(r);
                inputBuffer.putFloat(g);
                inputBuffer.putFloat(b);
            }
        }

        inputBuffer.rewind();
        if (resizedBitmap != bitmap) {
            resizedBitmap.recycle();
        }
        return inputBuffer;
    }

    /**
     * Load model file from assets into ByteBuffer.
     */
    private ByteBuffer loadModelFile(String modelPath) {
        try {
            InputStream is = mContext.getAssets().open(modelPath);
            byte[] bytes = new byte[is.available()];
            is.read(bytes);
            is.close();
            ByteBuffer buffer = ByteBuffer.allocateDirect(bytes.length);
            buffer.put(bytes);
            buffer.rewind();
            Log.i(TAG, "Model file loaded: " + bytes.length + " bytes");
            return buffer;
        } catch (Exception e) {
            Log.e(TAG, "Error loading model file: " + e.getMessage());
            return null;
        }
    }

    /**
     * Release model resources.
     */
    public void release() {
        if (isModelLoaded && netEnv != 0) {
            unloadModel(netEnv);
            isModelLoaded = false;
            Log.i(TAG, "Pet model released");
        }
    }

    public boolean isModelLoaded() {
        return isModelLoaded;
    }
}
