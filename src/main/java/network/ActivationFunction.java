package main.java.network;

public class ActivationFunction {

    // ReLU: if negative become 0, if positive keep it
    // use in hidden layer
    public static double relu(double x) {
        return Math.max(0, x);
    }

    // ReLU derivative: use in backpropagation
    // if x > 0 slope is 1, if x <= 0 slope is 0
    public static double reluDerivative(double x) {
        return x > 0 ? 1.0 : 0.0;
    }

    // Softmax: convert 10 output numbers into probabilities (sum = 1)
    // use in output layer
    public static double[] softmax(double[] x) {
        double max = x[0];
        for (double v : x) {
            if (v > max) max = v;  // find max first, prevent number overflow
        }

        double sum = 0;
        double[] result = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            result[i] = Math.exp(x[i] - max);
            sum += result[i];
        }
        for (int i = 0; i < x.length; i++) {
            result[i] /= sum;  // divide by total so all values add up to 1
        }
        return result;
    }
}