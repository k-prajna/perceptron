import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# --- 1. The Perceptron Class ---
class Perceptron:
    def __init__(self, learning_rate=0.01, n_iters=1000):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.activation_func = self._unit_step_func
        self.weights = None
        self.bias = None
        self.accuracies = []

    def _unit_step_func(self, x):
        return np.where(x >= 0, 1, 0)
    
    def accuracy(self, X, y):
        predictions = self.predict(X)
        return np.sum(predictions == y) / len(y)

    def fit(self, X, y):
        n_samples, n_features = X.shape
        
        # Initialize weights
        self.weights = np.zeros(n_features)
        self.bias = 0

        y_ = np.array([1 if i > 0 else 0 for i in y])

        for _ in range(self.n_iters):
            for idx, x_i in enumerate(X):
                linear_output = np.dot(x_i, self.weights) + self.bias
                y_predicted = self.activation_func(linear_output)
                
                # Perceptron update rule
                update = self.lr * (y_[idx] - y_predicted)
                self.weights += update * x_i
                self.bias += update
            
            # Track accuracy
            acc = self.accuracy(X, y_)
            self.accuracies.append(acc)

    def predict(self, X):
        linear_output = np.dot(X, self.weights) + self.bias
        return self.activation_func(linear_output)

# --- 2. Generate Application Data ---
# Data: [GPA (0-4.0), Entrance Score (0-100)]
# Rule: Generally, GPA > 3.0 AND Score > 70 gets admitted, but with some noise
def generate_data(n_samples=100):
    np.random.seed(42)
    X = np.random.rand(n_samples, 2)
    X[:, 0] = X[:, 0] * 4.0  # Scale to 0-4.0 GPA
    X[:, 1] = X[:, 1] * 100  # Scale to 0-100 Score
    
    # Simple linear separation rule for ground truth (approximate)
    # 20 * GPA + Score - 140 > 0  (Example decision boundary)
    y = np.where((20 * X[:, 0] + X[:, 1] - 140) > 0, 1, 0)
    return X, y

# --- 3. Visualization and Running ---
def visualize(X, y, p):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # --- Plot 1: Decision Boundary ---
    ax1.scatter(X[:, 0], X[:, 1], c=y, cmap='bwr', alpha=0.6, edgecolors='k', label='Students')
    
    x0_1 = np.amin(X[:, 0])
    x0_2 = np.amax(X[:, 0])
    
    if p.weights[1] != 0:
        x1_1 = (-p.weights[0] * x0_1 - p.bias) / p.weights[1]
        x1_2 = (-p.weights[0] * x0_2 - p.bias) / p.weights[1]
        ax1.plot([x0_1, x0_2], [x1_1, x1_2], 'k--', lw=2, label='Decision Boundary')
    
    ax1.set_xlabel('GPA (Grade Point Average)')
    ax1.set_ylabel('Entrance Exam Score')
    ax1.set_title('Admission Eligibility Decision Boundary')
    ax1.legend(['Not Admitted', 'Admitted', 'Decision Boundary']) 
    ax1.set_ylim(0, 110)
    ax1.grid(True, linestyle=':', alpha=0.6)

    # --- Plot 2: Learning Curve ---
    ax2.plot(range(1, len(p.accuracies) + 1), p.accuracies, 'b-', lw=2)
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Perceptron Learning Progress')
    ax2.grid(True)
    ax2.set_ylim(0, 1.05)

    # --- Interactive Testing ---
    def on_click(event):
        if event.inaxes != ax1: return
        
        gpa = event.xdata
        score = event.ydata
        
        prediction = p.predict(np.array([[gpa, score]]))
        
        status = "Admitted! ✅" if prediction[0] == 1 else "Not Admitted ❌"
        color = 'green' if prediction[0] == 1 else 'red'
        
        ax1.plot(gpa, score, 'o', color=color, markersize=12, markeredgecolor='black')
        ax1.annotate(status, (gpa, score), xytext=(10, 10), textcoords='offset points', 
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=color, alpha=0.9))
        fig.canvas.draw()

    fig.canvas.mpl_connect('button_press_event', on_click)
    
    plt.text(0.5, 0.02, "Click on the Left Graph to test a new student!", 
             transform=fig.transFigure, ha='center', fontsize=12, color='blue')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    print("Generating student data...")
    X, y = generate_data()
    
    print("Training Perceptron...")
    p = Perceptron(learning_rate=0.01, n_iters=1000)
    p.fit(X, y)
    
    print("Training complete! Opening visualization...")
    print("Weights:", p.weights)
    print("Bias:", p.bias)
    
    visualize(X, y, p)
