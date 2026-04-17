package test.java.network;

import main.java.network.ActivationFunction;
import main.java.network.Layer;
import main.java.network.NeuralNetwork;
import org.junit.Test;
import static org.junit.Assert.*;

import java.util.Arrays;
import java.util.Random;

public class NeuralNetworkTest {

    static final double EPSILON = 1e-6; // tolerance for double comparison
    Random rand = new Random(42); // fixed seed so tests are repeatable

    // ── ActivationFunction tests ──────────────────────────────────────────────

    @Test
    public void testRelu_positiveInput_returnsSame() {
        assertEquals(3.5, ActivationFunction.relu(3.5), EPSILON);
    }

    @Test
    public void testRelu_negativeInput_returnsZero() {
        assertEquals(0.0, ActivationFunction.relu(-2.0), EPSILON);
    }

    @Test
    public void testRelu_zero_returnsZero() {
        assertEquals(0.0, ActivationFunction.relu(0.0), EPSILON);
    }

    @Test
    public void testReluDerivative_positive_returnsOne() {
        assertEquals(1.0, ActivationFunction.reluDerivative(1.0), EPSILON);
    }

    @Test
    public void testReluDerivative_negative_returnsZero() {
        assertEquals(0.0, ActivationFunction.reluDerivative(-1.0), EPSILON);
    }

    @Test
    public void testSoftmax_outputSumsToOne() {
        double[] input = { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0 };
        double[] result = ActivationFunction.softmax(input);
        double sum = 0;
        for (double v : result)
            sum += v;
        assertEquals(1.0, sum, EPSILON);
    }

    @Test
    public void testSoftmax_allOutputsPositive() {
        double[] input = { -5.0, 0.0, 5.0, 2.0, -1.0, 3.0, 1.0, -2.0, 4.0, 0.5 };
        double[] result = ActivationFunction.softmax(input);
        for (double v : result)
            assertTrue(v > 0);
    }

    @Test
    public void testSoftmax_largestInputHasHighestProb() {
        double[] input = { 1.0, 2.0, 9.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 0.0 };
        double[] result = ActivationFunction.softmax(input);
        int maxIdx = 0;
        for (int i = 1; i < result.length; i++) {
            if (result[i] > result[maxIdx])
                maxIdx = i;
        }
        assertEquals(2, maxIdx); // index 2 has value 9.0, should have highest prob
    }

    // ── Layer tests ───────────────────────────────────────────────────────────

    @Test
    public void testLayer_outputSize_matchesExpected() {
        Layer layer = new Layer(784, 128);
        double[] input = new double[784];
        double[] output = layer.forward(input, false);
        assertEquals(128, output.length);
    }

    @Test
    public void testLayer_outputLayer_outputSizeTen() {
        Layer layer = new Layer(128, 10);
        double[] input = new double[128];
        double[] output = layer.forward(input, true);
        assertEquals(10, output.length);
    }

    @Test
    public void testLayer_reluOutput_noNegativeValues() {
        Layer layer = new Layer(784, 128);
        double[] input = new double[784];
        for (int i = 0; i < input.length; i++)
            input[i] = rand.nextGaussian();
        double[] output = layer.forward(input, false);
        for (double v : output)
            assertTrue(v >= 0); // ReLU never outputs negative
    }

    @Test
    public void testLayer_softmaxOutput_sumsToOne() {
        Layer layer = new Layer(128, 10);
        double[] input = new double[128];
        for (int i = 0; i < input.length; i++)
            input[i] = rand.nextGaussian();
        double[] output = layer.forward(input, true);
        double sum = 0;
        for (double v : output)
            sum += v;
        assertEquals(1.0, sum, EPSILON);
    }

    // ── NeuralNetwork tests ───────────────────────────────────────────────────

    @Test
    public void testNeuralNetwork_forward_outputsTenProbabilities() {
        NeuralNetwork nn = new NeuralNetwork(784, 128, 10);
        double[] input = new double[784];
        double[] output = nn.forward(input);
        assertEquals(10, output.length);
    }

    @Test
    public void testNeuralNetwork_forward_probabilitiesSumToOne() {
        NeuralNetwork nn = new NeuralNetwork(784, 128, 10);
        double[] input = new double[784];
        for (int i = 0; i < input.length; i++)
            input[i] = rand.nextDouble();
        double[] output = nn.forward(input);
        double sum = 0;
        for (double v : output)
            sum += v;
        assertEquals(1.0, sum, EPSILON);
    }

    @Test
    public void testNeuralNetwork_predict_returnsValidDigit() {
        NeuralNetwork nn = new NeuralNetwork(784, 128, 10);
        double[] input = new double[784];
        for (int i = 0; i < input.length; i++)
            input[i] = rand.nextDouble();
        int prediction = nn.predict(input);
        assertTrue(prediction >= 0 && prediction <= 9);
    }

    @Test
    public void testNeuralNetwork_train_reducesLossOverTime() {
        // after many training steps on the same sample, network should get it right
        NeuralNetwork nn = new NeuralNetwork(784, 128, 10);
        double[] input = new double[784];
        for (int i = 0; i < input.length; i++)
            input[i] = rand.nextDouble();
        int label = 3;

        // train 500 times on same sample
        for (int i = 0; i < 500; i++)
            nn.train(input, label, 0.01);

        assertEquals(label, nn.predict(input));
    }

    @Test
    public void testNeuralNetwork_randomInputs_noCrash() {
        // just make sure nothing throws an exception with random inputs
        NeuralNetwork nn = new NeuralNetwork(784, 128, 10);
        for (int i = 0; i < 100; i++) {
            double[] input = new double[784];
            for (int j = 0; j < input.length; j++)
                input[j] = rand.nextGaussian();
            nn.train(input, rand.nextInt(10), 0.01);
        }
    }

    @Test
    public void testTrain_weightsChangeAfterTraining() {
        NeuralNetwork nn = new NeuralNetwork(784, 128, 10);
        double[] input = new double[784];
        for (int i = 0; i < input.length; i++)
            input[i] = rand.nextDouble();

        // 记录训练前所有权重
        Layer firstLayer = nn.getLayers()[0];
        double[][] weightsBefore = new double[firstLayer.weights.length][];
        for (int i = 0; i < firstLayer.weights.length; i++)
            weightsBefore[i] = firstLayer.weights[i].clone();

        nn.train(input, 5, 0.01);

        // 至少有一个权重发生了变化
        boolean anyChanged = false;
        for (int i = 0; i < firstLayer.weights.length; i++)
            for (int j = 0; j < firstLayer.weights[i].length; j++)
                if (Math.abs(firstLayer.weights[i][j] - weightsBefore[i][j]) > EPSILON) {
                    anyChanged = true;
                    break;
                }

        assertTrue("No weights changed after training", anyChanged);
    }

    @Test
    public void testTrain_singleSample_learns() {
        NeuralNetwork nn = new NeuralNetwork(784, 128, 10);
        double[] x = new double[784];
        for (int i = 0; i < 784; i++)
            x[i] = Math.random();
        int y = 3;
        for (int i = 0; i < 500; i++)
            nn.train(x, y, 0.01);
        assertEquals(y, nn.predict(x));
    }
}