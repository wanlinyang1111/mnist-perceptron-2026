package main.java;

import main.java.data.MnistLoader;
import main.java.network.NeuralNetwork;

public class Main {

    public static void main(String[] args) throws Exception {

        // file paths for MNIST data
        String trainImages = "data/train-images-idx3-ubyte";
        String trainLabels = "data/train-labels-idx1-ubyte";
        String testImages  = "data/t10k-images-idx3-ubyte";
        String testLabels  = "data/t10k-labels-idx1-ubyte";

        // load data
        System.out.println("Loading MNIST data...");
        double[][] trainX = MnistLoader.loadImages(trainImages);
        int[]      trainY = MnistLoader.loadLabels(trainLabels);
        double[][] testX  = MnistLoader.loadImages(testImages);
        int[]      testY  = MnistLoader.loadLabels(testLabels);
        System.out.println("Loaded " + trainX.length + " training samples, " + testX.length + " test samples.");

        // create network: 784 inputs, 128 hidden neurons, 10 outputs
        NeuralNetwork nn = new NeuralNetwork(784, 128, 10);

        // training
        int epochs = 5;          // how many times we go through all training data
        double lr  = 0.01;       // learning rate
        System.out.println("Training for " + epochs + " epochs...");

        for (int epoch = 0; epoch < epochs; epoch++) {
            for (int i = 0; i < trainX.length; i++) {
                nn.train(trainX[i], trainY[i], lr);
            }

            // check accuracy on test set after each epoch
            int correct = 0;
            for (int i = 0; i < testX.length; i++) {
                if (nn.predict(testX[i]) == testY[i]) correct++;
            }
            double accuracy = 100.0 * correct / testX.length;
            System.out.printf("Epoch %d: accuracy = %.2f%%%n", epoch + 1, accuracy);
        }

        // print confusion matrix
        System.out.println("\nConfusion Matrix (rows = actual, cols = predicted):");
        int[][] matrix = new int[10][10];
        for (int i = 0; i < testX.length; i++) {
            int actual    = testY[i];
            int predicted = nn.predict(testX[i]);
            matrix[actual][predicted]++;
        }

        // print header
        System.out.print("     ");
        for (int i = 0; i < 10; i++) System.out.printf("%5d", i);
        System.out.println();

        // print rows
        for (int i = 0; i < 10; i++) {
            System.out.printf("%4d:", i);
            for (int j = 0; j < 10; j++) {
                System.out.printf("%5d", matrix[i][j]);
            }
            System.out.println();
        }
    }
}