package main.java.data;

import java.io.*;
import java.nio.file.*;

public class MnistLoader {

    // load images from MNIST binary file
    // returns array of images, each image is 784 doubles (0.0 to 1.0)
    public static double[][] loadImages(String filePath) throws IOException {
        byte[] data = Files.readAllBytes(Paths.get(filePath));

        // first 16 bytes are header info, skip them
        // byte 4-7: number of images
        // byte 8-11: number of rows (28)
        // byte 12-15: number of cols (28)
        int numImages = toInt(data, 4);
        int rows = toInt(data, 8);
        int cols = toInt(data, 12);
        int pixelsPerImage = rows * cols;  // should be 784

        double[][] images = new double[numImages][pixelsPerImage];

        int offset = 16;  // pixel data starts at byte 16
        for (int i = 0; i < numImages; i++) {
            for (int j = 0; j < pixelsPerImage; j++) {
                // convert byte (0-255) to double (0.0-1.0)
                images[i][j] = (data[offset++] & 0xFF) / 255.0;
            }
        }

        return images;
    }

    // load labels from MNIST binary file
    // returns array of ints (0-9)
    public static int[] loadLabels(String filePath) throws IOException {
        byte[] data = Files.readAllBytes(Paths.get(filePath));

        // first 8 bytes are header, skip them
        // byte 4-7: number of labels
        int numLabels = toInt(data, 4);

        int[] labels = new int[numLabels];

        int offset = 8;  // label data starts at byte 8
        for (int i = 0; i < numLabels; i++) {
            labels[i] = data[offset++] & 0xFF;  // convert byte to int
        }

        return labels;
    }

    // helper: read 4 bytes from position and convert to int
    private static int toInt(byte[] data, int offset) {
        return ((data[offset] & 0xFF) << 24) |
                ((data[offset + 1] & 0xFF) << 16) |
                ((data[offset + 2] & 0xFF) << 8) |
                (data[offset + 3] & 0xFF);
    }
}