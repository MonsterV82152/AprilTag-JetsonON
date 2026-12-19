package atjtest;

/** Minimal JNI wrapper around the atj detector plugin contract. */
public final class NativeDetector implements AutoCloseable {
    static {
        System.loadLibrary("atj_jni");
    }

    private long handle;

    public NativeDetector(int maxDetections) {
        handle = nativeCreate(maxDetections);
        if (handle == 0) {
            throw new IllegalStateException("atj_create failed");
        }
    }

    /**
     * @param gray width*height 8-bit grayscale, row-major
     * @param corners out: maxDetections*8 floats (4 corners x,y)
     * @param ids out: maxDetections tag ids
     * @param margins out: maxDetections decision margins
     * @return number of detections
     */
    public int detect(byte[] gray, int width, int height, long frameId, long timestampNs,
                      float[] corners, int[] ids, float[] margins) {
        if (handle == 0) {
            throw new IllegalStateException("detector is closed");
        }
        return nativeDetect(handle, gray, width, height, frameId, timestampNs, corners, ids,
                margins);
    }

    @Override
    public void close() {
        if (handle != 0) {
            nativeDestroy(handle);
            handle = 0;
        }
    }

    private static native long nativeCreate(int maxDetections);

    private static native int nativeDetect(long handle, byte[] gray, int width, int height,
            long frameId, long timestampNs, float[] corners, int[] ids, float[] margins);

    private static native void nativeDestroy(long handle);
}
