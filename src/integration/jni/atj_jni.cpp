#include <jni.h>

#include <atj/atj.h>

#include <vector>

namespace {

atj_detector* as_detector(jlong handle) {
    return reinterpret_cast<atj_detector*>(handle);
}

}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_atjtest_NativeDetector_nativeCreate(JNIEnv*, jclass, jint max_detections) {
    atj_config cfg{};
    cfg.struct_size = sizeof(atj_config);
    cfg.max_detections = static_cast<int>(max_detections);
    return reinterpret_cast<jlong>(atj_create(&cfg));
}

extern "C" JNIEXPORT jint JNICALL
Java_atjtest_NativeDetector_nativeDetect(JNIEnv* env, jclass, jlong handle,
                                         jbyteArray gray, jint width, jint height,
                                         jlong frame_id, jlong timestamp_ns,
                                         jfloatArray out_corners, jintArray out_ids,
                                         jfloatArray out_margins) {
    if (handle == 0 || !gray || width <= 0 || height <= 0 || !out_corners ||
        !out_ids)
        return 0;
    const size_t n_pixels = static_cast<size_t>(width) * height;
    if (env->GetArrayLength(gray) < static_cast<jsize>(n_pixels)) return 0;
    const jint max_det = env->GetArrayLength(out_ids);
    if (max_det <= 0 || env->GetArrayLength(out_corners) < max_det * 8) return 0;

    // v0: copy pixels into native memory; zero-copy direct-buffer handoff later.
    std::vector<uint8_t> buf(n_pixels);
    env->GetByteArrayRegion(gray, 0, static_cast<jsize>(n_pixels),
                            reinterpret_cast<jbyte*>(buf.data()));
    if (env->ExceptionCheck()) return 0;

    std::vector<atj_detection> dets(static_cast<size_t>(max_det));
    atj_frame frame{};
    frame.frame_id = static_cast<uint64_t>(frame_id);
    frame.timestamp_ns = static_cast<int64_t>(timestamp_ns);
    frame.width = static_cast<uint16_t>(width);
    frame.height = static_cast<uint16_t>(height);
    frame.gray = buf.data();

    atj_result result{};
    result.dets = dets.data();
    result.capacity = static_cast<uint32_t>(max_det);
    result.count = 0;
    atj_detect(as_detector(handle), &frame, &result);

    const jint count = static_cast<jint>(result.count);
    std::vector<jfloat> corners(static_cast<size_t>(count) * 8);
    std::vector<jint> ids(static_cast<size_t>(count));
    std::vector<jfloat> margins(static_cast<size_t>(count));
    for (jint i = 0; i < count; ++i) {
        ids[i] = dets[i].id;
        margins[i] = dets[i].decision_margin;
        for (int c = 0; c < 8; ++c) corners[i * 8 + c] = dets[i].corners[c];
    }
    if (count > 0) {
        env->SetFloatArrayRegion(out_corners, 0, count * 8, corners.data());
        env->SetIntArrayRegion(out_ids, 0, count, ids.data());
        if (out_margins)
            env->SetFloatArrayRegion(out_margins, 0, count, margins.data());
    }
    return count;
}

extern "C" JNIEXPORT void JNICALL
Java_atjtest_NativeDetector_nativeDestroy(JNIEnv*, jclass, jlong handle) {
    if (handle != 0) atj_destroy(as_detector(handle));
}
