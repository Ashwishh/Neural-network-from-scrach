import numpy as np
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Subset
from torch.utils.data import DataLoader

from collections import defaultdict

transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
mnist_train = torchvision.datasets.MNIST(root="./data", train=True, transform=transform, download=True)


def sed(x,y,samples_per_class=1000):
    num_classes = 10
    selected_x = []
    selected_y = []

    for digit in range(num_classes):
        indices = np.where(y == digit)[0]
        chosen = np.random.choice(indices, samples_per_class, replace=False)
        selected_x.append(x[chosen])
        selected_y.append(y[chosen])

    x_balanced = np.concatenate(selected_x, axis=0)
    y_balanced = np.concatenate(selected_y, axis=0)
   
    indices = np.arange(x_balanced.shape[0])
    np.random.shuffle(indices)
   
    x_balanced = x_balanced[indices]
    y_balanced = y_balanced[indices]
   
    return x_balanced, y_balanced
class NerualNetwork():

    def __init__(self):

        np.random.seed(1)

        self.synaptic_weights_hidden1 = 2 * np.random.random((784, 300)) - 1
        self.synaptic_weights_hidden2 = 2 * np.random.random((300, 200)) - 1
        self.synaptic_weights_hidden3 = 2 * np.random.random((200, 100)) - 1
        self.synaptic_weights_result = 2 * np.random.random((100, 10)) - 1
        self.bias_hidden1 = np.full((1, 300), 0.01)
        self.bias_hidden2 = np.full((1, 200), 0.01)
        self.bias_hidden3 = np.full((1, 100), 0.01)
        self.bias_result = np.full((1, 10), 0.01)

    def ReLU(self, x):
        return np.maximum(0, x)

    def ReLU_derivative(self, x):
        return np.where(x > 0, 1, 0)

    def CE(self, x, y):
        return -np.mean(np.sum(x * np.log(y + 1e-8), axis=1))

    def softmax(self, x):
        exp_value = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_value / np.sum(exp_value, axis=1, keepdims=True)

    def train(self, training_input, training_output, training_iterations, learning_rate=0.01):

        for iteration in range(training_iterations):

            hidden1_input = np.dot(training_input, self.synaptic_weights_hidden1) + self.bias_hidden1
            hidden1_output = self.ReLU(hidden1_input)

            hidden2_input = np.dot(hidden1_output, self.synaptic_weights_hidden2) + self.bias_hidden2
            hidden2_output = self.ReLU(hidden2_input)

            hidden3_input = np.dot(hidden2_output, self.synaptic_weights_hidden3) + self.bias_hidden3
            hidden3_output = self.ReLU(hidden3_input)

            result_input = np.dot(hidden3_output, self.synaptic_weights_result) + self.bias_result
            r = result_input
            result_output = self.softmax(r)

            result_error = result_output - training_output
            grad_r = np.dot(hidden3_output.T, result_error)

            hidden3_error = np.dot(result_error, self.synaptic_weights_result.T) * self.ReLU_derivative(hidden3_output)
            grad_3 = np.dot(hidden2_output.T, hidden3_error)

            hidden2_error = np.dot(hidden3_error, self.synaptic_weights_hidden3.T) * self.ReLU_derivative(hidden2_output)
            grad_2 = np.dot(hidden1_output.T, hidden2_error)

            hidden1_error = np.dot(hidden2_error, self.synaptic_weights_hidden2.T) * self.ReLU_derivative(hidden1_output)
            grad_1 = np.dot(training_input.T, hidden1_error)

            self.synaptic_weights_hidden1 -= learning_rate * grad_1
            self.synaptic_weights_hidden2 -= learning_rate * grad_2
            self.synaptic_weights_hidden3 -= learning_rate * grad_3
            self.synaptic_weights_result -= learning_rate * grad_r

            self.bias_hidden1 -= learning_rate * np.sum(hidden1_error, axis=0, keepdims=True)
            self.bias_hidden2 -= learning_rate * np.sum(hidden2_error, axis=0, keepdims=True)
            self.bias_hidden3 -= learning_rate * np.sum(hidden3_error, axis=0, keepdims=True)
            self.bias_result -= learning_rate * np.sum(result_error, axis=0, keepdims=True)
            
            if iteration % 1000 == 0:
                loss = self.CE(training_output,result_output)
                print(f"iteration {iteration}, loss: {loss:.4f}")

    def think(self, input):

        input = input.astype(float)

        hidden1_input = np.dot(input, self.synaptic_weights_hidden1) + self.bias_hidden1
        hidden1_output = self.ReLU(hidden1_input)

        hidden2_input = np.dot(hidden1_output, self.synaptic_weights_hidden2) + self.bias_hidden2
        hidden2_output = self.ReLU(hidden2_input)

        hidden3_input = np.dot(hidden2_output, self.synaptic_weights_hidden3) + self.bias_hidden3
        hidden3_output = self.ReLU(hidden3_input)

        result_input = np.dot(hidden3_output, self.synaptic_weights_result) + self.bias_result
        result_output = self.softmax(result_input)

        return result_output

def one_hot_encode(y, num_classes=10):
    one_hot = np.zeros((len(y), num_classes))
    one_hot[np.arange(len(y)), y] = 1
    return one_hot

if __name__ == "__main__":

    neural_net = NerualNetwork()

    training_x = mnist_train.data
    training_y = mnist_train.targets

    training_x_np = training_x.numpy()
    training_y_np = training_y.numpy()

    training_input, training_output = sed(training_x_np, training_y_np, samples_per_class=1000)
    
    
    training_input = training_input.reshape(training_input.shape[0], -1).astype(np.float32) / 255.0
    training_output = one_hot_encode(training_output)

    neural_net.train(training_input, training_output, 10000, learning_rate=0.01)

    print("hidden1 synaptic and bias value learning: ")
    print(neural_net.synaptic_weights_hidden1)
    print(neural_net.bias_hidden1)

    print("hidden2 synaptic and bias value learning: ")
    print(neural_net.synaptic_weights_hidden2)
    print(neural_net.bias_hidden2)

    print("hidden3 synaptic ande bias value learning: ")
    print(neural_net.synaptic_weights_hidden3)
    print(neural_net.bias_hidden3)

    print("result output values and bias learning: ")
    print(neural_net.synaptic_weights_result)
    print(neural_net.bias_result)

np.savez("trained_weights.npz",
         w1=neural_net.synaptic_weights_hidden1,
         w2=neural_net.synaptic_weights_hidden2,
         w3=neural_net.synaptic_weights_hidden3,
         wr=neural_net.synaptic_weights_result,
         b1=neural_net.bias_hidden1,
         b2=neural_net.bias_hidden2,
         b3=neural_net.bias_hidden3,
         br=neural_net.bias_result)