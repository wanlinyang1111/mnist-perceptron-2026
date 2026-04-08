package main.java.network;

import java.util.Random;

public class Layer {

    public double[][] weights;  // weights[i][j] = weight from neuron j (prev layer) to neuron i (this layer)
    public double[] biases;     // one bias per neuron in this layer
    public double[] output;     // output after activation
    public double[] rawOutput;  // output before activation (need this for backprop)
    public double[] delta;      // error signal for backprop

    int inputSize;
    int outputSize;

    public Layer(int inputSize, int outputSize) {
        this.inputSize = inputSize;
        this.outputSize = outputSize;

        weights = new double[outputSize][inputSize];
        biases = new double[outputSize];
        output = new double[outputSize];
        rawOutput = new double[outputSize];
        delta = new double[outputSize];

        // randomly initialize weights and biases
        // use He initialization: helps ReLU layers learn faster
        Random rand = new Random();
        double scale = Math.sqrt(2.0 / inputSize);
        for (int i = 0; i < outputSize; i++) {
            for (int j = 0; j < inputSize; j++) {
                weights[i][j] = rand.nextGaussian() * scale;
            }
            biases[i] = 0.0;  // start biases at 0
        }
    }

    // forward pass: take input, compute output
    // isOutputLayer: if true use softmax, if false use ReLU
    public double[] forward(double[] input, boolean isOutputLayer) {
        for (int i = 0; i < outputSize; i++) {
            double sum = biases[i];
            for (int j = 0; j < inputSize; j++) {
                sum += weights[i][j] * input[j];
            }
            rawOutput[i] = sum;  // save raw value for backprop
        }

        if (isOutputLayer) {
            output = ActivationFunction.softmax(rawOutput);
        } else {
            for (int i = 0; i < outputSize; i++) {
                output[i] = ActivationFunction.relu(rawOutput[i]);
            }
        }

        return output;
    }
}