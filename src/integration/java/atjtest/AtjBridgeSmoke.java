package atjtest;

import java.nio.file.Files;
import java.nio.file.Path;

/** JNI smoke test: run the detector on a raw grayscale frame and print results. */
public final class AtjBridgeSmoke {
    public static void main(String[] args) throws Exception {
        if (args.length < 3) {
            System.err.println("usage: AtjBridgeSmoke <gray.raw> <width> <height> [expected_id]");
            System.exit(2);
        }
        byte[] gray = Files.readAllBytes(Path.of(args[0]));
        int width = Integer.parseInt(args[1]);
        int height = Integer.parseInt(args[2]);
        int expectedId = args.length > 3 ? Integer.parseInt(args[3]) : -1;
        if (gray.length != width * height) {
            System.err.printf("FAIL: raw size %d != %d x %d%n", gray.length, width, height);
            System.exit(2);
        }

        final int maxDetections = 32;
        float[] corners = new float[maxDetections * 8];
        int[] ids = new int[maxDetections];
        float[] margins = new float[maxDetections];

        try (NativeDetector detector = new NativeDetector(maxDetections)) {
            int n = detector.detect(gray, width, height, 0L, 0L, corners, ids, margins);
            System.out.println("detections: " + n);
            boolean found = expectedId < 0;
            for (int i = 0; i < n; i++) {
                System.out.printf("id=%d corner0=(%.2f,%.2f) margin=%.2f%n", ids[i],
                        corners[i * 8], corners[i * 8 + 1], margins[i]);
                if (ids[i] == expectedId) {
                    found = true;
                }
            }
            if (!found) {
                System.err.println("FAIL: expected id " + expectedId + " not found");
                System.exit(1);
            }
            System.out.println("PASS");
        }
    }
}
