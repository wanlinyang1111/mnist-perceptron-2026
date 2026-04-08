package main.java.network;

public class NeuralNetwork {

    private Layer[] layers;
    private int numLayers;

    // inputSize: 784 (28x28 pixels)
    // hiddenSize: number of neurons in hidden layer (we use 128)
    // outputSize: 10 (digits 0-9)
    public NeuralNetwork(int inputSize, int hiddenSize, int outputSize) {
        numLayers = 2;
        layers = new Layer[numLayers];

        // layer 0: input -> hidden (use ReLU)
        layers[0] = new Layer(inputSize, hiddenSize);

        // layer 1: hidden -> output (use Softmax)
        layers[1] = new Layer(hiddenSize, outputSize);
    }

    // forward pass: feed input through all layers, return output probabilities
    public double[] forward(double[] input) {
        double[] current = input;
        for (int i = 0; i < numLayers; i++) {
            boolean isOutputLayer = (i == numLayers - 1);
            current = layers[i].forward(current, isOutputLayer);
        }
        return current;  // array of 10 probabilities
    }

    // get predicted digit: index of highest probability
    public int predict(double[] input) {
        double[] probs = forward(input);
        int best = 0;
        for (int i = 1; i < probs.length; i++) {
            if (probs[i] > probs[best]) best = i;
        }
        return best;
    }

    // backpropagation: adjust weights based on error
    // learningRate: how big each adjustment step is (we use 0.01)
    public void backward(double[] input, int correctLabel, double learningRate) {

        double[] probs = layers[numLayers - 1].output;

        // step 1: compute delta for output layer
        // for softmax + cross entropy loss, delta = prob - 1 (if correct) or prob (if wrong)
        for (int i = 0; i < probs.length; i++) {
            layers[numLayers - 1].delta[i] = probs[i] - (i == correctLabel ? 1.0 : 0.0);
        }

        // step 2: propagate delta backwards through hidden layers
        for (int l = numLayers - 2; l >= 0; l--) {
            Layer curr = layers[l];
            Layer next = layers[l + 1];

            for (int i = 0; i < curr.outputSize; i++) {
                double error = 0;
                for (int j = 0; j < next.outputSize; j++) {
                    error += next.weights[j][i] * next.delta[j];
                }
                // multiply by ReLU derivative
                curr.delta[i] = error * ActivationFunction.reluDerivative(curr.rawOutput[i]);
            }
        }

        // step 3: update weights and biases
        double[] prevOutput = input;
        for (int l = 0; l < numLayers; l++) {
            Layer layer = layers[l];
            for (int i = 0; i < layer.outputSize; i++) {
                for (int j = 0; j < layer.inputSize; j++) {
                    layer.weights[i][j] -= learningRate * layer.delta[i] * prevOutput[j];
                }
                layer.biases[i] -= learningRate * layer.delta[i];
            }
            prevOutput = layer.output;
        }
    }

    // train one sample at a time
    public void train(double[] input, int correctLabel, double learningRate) {
        forward(input);
        backward(input, correctLabel, learningRate);
    }

    public Layer[] getLayers() {
        return layers;
    }
}