/**
 * Copyright 2020 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <jni.h>
#include <android/bitmap.h>
#include <android/log.h>
#include <cstring>
#include <vector>
#include <string>
#include <unordered_map>
#include "include/errorcode.h"
#include "include/ms_tensor.h"
#include "MSNetWork.h"

#define MS_PRINT(format, ...) __android_log_print(ANDROID_LOG_INFO, "PetMSJNI", format, ##__VA_ARGS__)

char *PetCreateLocalModelBuffer(JNIEnv *env, jobject modelBuffer) {
    jbyte *modelAddr = static_cast<jbyte *>(env->GetDirectBufferAddress(modelBuffer));
    int modelLen = static_cast<int>(env->GetDirectBufferCapacity(modelBuffer));
    char *buffer(new char[modelLen]);
    memcpy(buffer, modelAddr, modelLen);
    return buffer;
}

/**
 * Process the MindSpore inference result.
 * Returns top-5 results in format: "index,score,index,score,..."
 */
std::string ProcessPetResult(std::unordered_map<std::string, mindspore::tensor::MSTensor *> msOutputs) {
    auto iter = msOutputs.begin();
    auto outputTensor = iter->second;

    float *scores = static_cast<float *>(outputTensor->MutableData());
    int elements = outputTensor->ElementsNum();
    MS_PRINT("Model output elements: %d", elements);

    // Find top-5 results
    const int TOP_K = 5;
    int topIdx[5] = {0};
    float topScores[5] = {0};

    for (int i = 0; i < elements; i++) {
        float s = scores[i];
        // Insert into top-K if larger than smallest
        for (int k = 0; k < TOP_K && k < elements; k++) {
            if (s > topScores[k]) {
                // Shift down
                for (int j = TOP_K - 1; j > k; j--) {
                    topScores[j] = topScores[j - 1];
                    topIdx[j] = topIdx[j - 1];
                }
                topScores[k] = s;
                topIdx[k] = i;
                break;
            }
        }
    }

    std::string result = "";
    int count = (elements < TOP_K) ? elements : TOP_K;
    for (int i = 0; i < count; i++) {
        if (i > 0) result += ",";
        result += std::to_string(topIdx[i]) + "," + std::to_string(topScores[i]);
        MS_PRINT("Top-%d: class %d, score %f", i + 1, topIdx[i], topScores[i]);
    }

    return result;
}

/**
 * Load model and create inference environment.
 */
extern "C"
JNIEXPORT jlong JNICALL
Java_com_mindspore_petclassify_PetModelExecutor_loadModel(JNIEnv *env,
                                                           jobject thiz,
                                                           jobject model_buffer,
                                                           jint num_thread) {
    if (nullptr == model_buffer) {
        MS_PRINT("error, buffer is nullptr!");
        return (jlong) nullptr;
    }
    jlong bufferLen = env->GetDirectBufferCapacity(model_buffer);
    if (0 == bufferLen) {
        MS_PRINT("error, bufferLen is 0!");
        return (jlong) nullptr;
    }

    char *modelBuffer = PetCreateLocalModelBuffer(env, model_buffer);
    if (modelBuffer == nullptr) {
        MS_PRINT("modelBuffer create failed!");
        return (jlong) nullptr;
    }

    void **petEnv = new void *;
    MSNetWork *petNet = new MSNetWork;
    *petEnv = petNet;

    mindspore::lite::Context *context = new mindspore::lite::Context;
    context->thread_num_ = num_thread;

    petNet->CreateSessionMS(modelBuffer, bufferLen, context);
    delete context;

    if (petNet->session() == nullptr) {
        MS_PRINT("MindSpore create session failed!.");
        delete petNet;
        delete petEnv;
        return (jlong) nullptr;
    }

    MS_PRINT("Pet model loaded successfully.");
    return (jlong) petEnv;
}

/**
 * Run inference with preprocessed float data from Java layer.
 * The input data is already resized to 224x224 and normalized.
 */
extern "C"
JNIEXPORT jstring JNICALL
Java_com_mindspore_petclassify_PetModelExecutor_runNet(JNIEnv *env,
                                                        jobject thiz,
                                                        jlong netEnv,
                                                        jobject inputData,
                                                        jint dataSize) {
    void **petEnv = reinterpret_cast<void **>(netEnv);
    if (petEnv == nullptr) {
        MS_PRINT("MindSpore error, petEnv is a nullptr.");
        return env->NewStringUTF("");
    }
    MSNetWork *petNet = static_cast<MSNetWork *>(*petEnv);

    auto mSession = petNet->session();
    if (mSession == nullptr) {
        MS_PRINT("MindSpore error, Session is a nullptr.");
        return env->NewStringUTF("");
    }

    auto msInputs = mSession->GetInputs();
    if (msInputs.size() == 0) {
        MS_PRINT("MindSpore error, msInputs.size() equals 0.");
        return env->NewStringUTF("");
    }
    auto inTensor = msInputs.front();

    // Get float data from Java ByteBuffer
    float *inputFloats = static_cast<float *>(env->GetDirectBufferAddress(inputData));
    if (inputFloats == nullptr) {
        MS_PRINT("Error: could not get direct buffer address");
        return env->NewStringUTF("");
    }

    // Copy preprocessed data to model input tensor
    memcpy(inTensor->MutableData(), inputFloats, dataSize * sizeof(float));

    // Run inference
    auto status = mSession->RunGraph();
    if (status != mindspore::lite::RET_OK) {
        MS_PRINT("MindSpore run net error: %d", status);
        return env->NewStringUTF("");
    }

    // Get output
    auto names = mSession->GetOutputTensorNames();
    std::unordered_map<std::string, mindspore::tensor::MSTensor *> msOutputs;
    for (const auto &name : names) {
        auto temp_dat = mSession->GetOutputByTensorName(name);
        msOutputs.insert(std::pair<std::string, mindspore::tensor::MSTensor *>{name, temp_dat});
    }

    std::string resultStr = ProcessPetResult(msOutputs);
    return env->NewStringUTF(resultStr.c_str());
}

/**
 * Unload model and release resources.
 */
extern "C"
JNIEXPORT jboolean JNICALL
Java_com_mindspore_petclassify_PetModelExecutor_unloadModel(JNIEnv *env,
                                                             jobject thiz,
                                                             jlong netEnv) {
    MS_PRINT("MindSpore release pet model.");
    void **petEnv = reinterpret_cast<void **>(netEnv);
    if (petEnv == nullptr) {
        MS_PRINT("MindSpore error, petEnv is a nullptr.");
        return (jboolean) false;
    }
    MSNetWork *petNet = static_cast<MSNetWork *>(*petEnv);
    petNet->ReleaseNets();
    return (jboolean) true;
}
