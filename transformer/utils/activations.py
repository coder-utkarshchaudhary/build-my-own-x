import numpy as np

def sigmoid(z: np.ndarray) -> np.ndarray:
    return np.where(z>=0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def softmax(z: np.ndarray) -> np.ndarray:
    denom = np.sum(np.exp(z), axis=0)
    return np.exp(z)/denom

def relu(z: np.ndarray) -> np.ndarray:
    return np.where(z>=0, z, 0)

def leaky_relu(z: np.ndarray, alpha: float) -> np.ndarray:
    return np.where(z>=0, z, alpha*z)

def tanh(z: np.ndarray) -> np.ndarray:
    return (np.exp(z)-np.exp(-z))/(np.exp(z)+np.exp(-z))

if __name__ == "__main__":
    test = np.array([0,1,0.5])
    print(sigmoid(test))
    print(softmax(test))
    print(np.sum(softmax(test), axis=0)==1)