import numpy as np
class Layer:
    def __init__(self, in_dims, out_dims, lr = 0.01):
        self.W = np.random.randn(in_dims, out_dims) * 0.01
        self.b = np.zeros((1, out_dims))
        self.lr = lr
    def forward(self, x):
        self.a = x
        return np.dot(x, self.W) + self.b
    def backward(self, y):
        dW = np.dot(self.a.T, y)
        db = np.sum(y,axis=0,keepdims=True)
        self.W -=self.lr*dW
        self.b -=self.lr*db
        dx = np.dot(y,self.W.T)
        return dx
        
def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return  exp_x/ np.sum(exp_x, axis=-1, keepdims=True)

class MlP:

    def __init__(self, in_dims, out_dims, hide_dims, lr = 0.01):
        self.fc1 = Layer(in_dims, hide_dims, lr)
        self.fc2 = Layer(hide_dims, out_dims, lr) 
        self.lr = lr
    def forward(self, x):
        a1 = self.fc1.forward(x)
        self.a1 = a1 
        a2 = self.fc2.forward(np.maxmium(0,a1))
        return softmax(a2)
    def backward(self,grad_out):
        ga_a2 = self.fc2.backward(grad_out)
        ga_a2 = np.where(self.a1>0 ,ga_a2, 0)
        ga_a1 = self.fc1.backward(ga_a2)

#####常见激活函数及倒数

def sigmoid(x):
    return np.exp(x)/(1+  np.exp(x) )
def sigmiod_deriv(x):
    return sigmoid(x)*(1-sigmoid(x))


def tanh(x):
    return np.tanh(x)
def tanh_deriv(x):
    return 1-tanh(x)**2

def relu(x):
    return np.maximum(x,0)
def relu_deriv(x):
    return np.where(x>0)

def leaky_relu(x, alpha = 0.01):
    return np.where(x>0, x, x*alpha)
def leaky_relu_deriv(x,alpha = 0.01):
    return np.where(x>0, 1, alpha)

def swish(x):
    return x*sigmoid(x)
def swish_deriv(x):
    s =  sigmoid(x)
    return s+ x*s*(1-s)

def softmax(x):
    exp_x = np.exp(x-np.max(x, axis=-1, keepdims=True))
    return exp_x/ np.sum(exp_x, axis= -1 ,keepdims= True)

def softplus(x):
    return np.log1p(np.exp(-np.abs(x)  ))+np.maximum(0,x)
def softplus_deriv(x):
    return sigmoid(x)


def BN(x, gamma, beta, eps = 1e-5):
    mu  = np.mean(x, axis=0)
    var = np.var(x,axis=0)
    x_hat =( x- mu) / np.sqrt(var+eps)
    out  = gamma*x_hat+beta
    return out,mu,var
def LN(x, gamma, beta, eps = 1e-5):
    mu  = np.mean(x, axis=1)
    var = np.var(x,axis=1)
    x_hat =( x- mu) / np.sqrt(var+eps)
    out  = gamma*x_hat+beta
    return out,mu,var





# class Layer:
#     def __init__(self, in_dims, out_dims, lr = 0.01):
#         self.W = np.random.randn(in_dims, out_dims) * 0.01;
#         self.b = np.zeros((1, out_dims))
#         self.lr = lr

#     def forward(self,x):
#         self.input = x
#         return np.dot(x, self.W) + self.b

#     def backward(self, grad_output):
#         self.grad_W = np.dot(self.input.T, grad_output)
#         self.grad_b = np.sum(grad_output, axis=0, keepdims=True)
#         self.W -= self.lr * self.grad_W
#         self.b -= self.lr * self.grad_b
#         self.grad_input = np.dot(grad_output, self.W.T)
#         return self.grad_input
# def softmax(x):
#     exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
#     return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

# class MLP:
#     def __init__(self, in_dims, out_dims, hidden_dims, lr = 0.01):
#         self.fc1 = Layer(in_dims, hidden_dims, lr)
#         self.fc2 = Layer(hidden_dims, out_dims, lr)
#     def forward(self, x):
#         x = self.fc1.forward(x)
#         self.fc1_output = x.copy()
#         x = np.maximum(0, x)
#         x = self.fc2.forward(x)
#         return softmax(x) 
#     def backward(self, grad_output):
#         grad_output = self.fc2.backward(grad_output)
#         grad_output = np.where(self.fc1_output > 0, grad_output, 0)
#         self.fc1.backward(grad_output)





# class conv2D:
#     def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, lr=0.01):
#         self.kernel_size = kernel_size
#         self.stride = stride
#         self.padding = padding
#         self.W = np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * 0.01
#         self.b = np.zeros((out_channels, 1))
#         self.lr = lr

#     def forward(self, x):
#         self.input = x
#         batch_size, in_channels, height, width = x.shape
#         out_height = (height + 2 * self.padding - self.kernel_size) // self.stride + 1
#         out_width = (width + 2 * self.padding - self.kernel_size) // self.stride + 1
        
#         padded_x = np.pad(x, ((0,), (0,), (self.padding,), (self.padding,)), mode='constant')
#         output = np.zeros((batch_size, self.W.shape[0], out_height, out_width))

#         for i in range(out_height):
#             for j in range(out_width):
#                 h_start = i * self.stride
#                 h_end = h_start + self.kernel_size
#                 w_start = j * self.stride
#                 w_end = w_start + self.kernel_size
                
#                 output[:, :, i, j] = np.tensordot(padded_x[:, :, h_start:h_end, w_start:w_end], 
#                                                    self.W, axes=((1, 2, 3), (1, 2, 3))) + self.b.reshape(self.W.shape[0], -1)
        
#         return output







# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# class CNN(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
#         super(CNN, self).__init__()
#         self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)

#     def forward(self, x):
#         return self.conv(x)


# class ResNetBlock(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
#         super(ResNetBlock, self).__init__()
#         self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
#         self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, stride, padding)
#         self.relu = nn.ReLU()

#     def forward(self, x):
#         residual = x
#         out = self.conv1(x)
#         out = self.relu(out)
#         out = self.conv2(out)
#         out += residual
#         out = self.relu(out)
#         return out