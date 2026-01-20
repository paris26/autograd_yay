const N: usize = 3;

// Step 2: Tensor struct to hold data and gradients
struct Tensor {
    data: [[f64; N]; N],
    grad: [[f64; N]; N],
}

impl Tensor {
    fn new(data: [[f64; N]; N]) -> Self {
        Tensor {
            data,
            grad: [[0.0; N]; N],
        }
    }
}

// Step 1: Matrix transpose helper
fn transpose(m: [[f64; N]; N]) -> [[f64; N]; N] {
    let mut result = [[0.0; N]; N];
    for i in 0..N {
        for j in 0..N {
            result[j][i] = m[i][j];
        }
    }
    result
}

fn matmul(a: [[f64; N]; N], b: [[f64; N]; N]) -> [[f64; N]; N] {
    let mut c = [[0.0; N]; N];
    for i in 0..N {
        for j in 0..N {
            for k in 0..N {
                c[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    c
}

// Step 3: Backward pass for matmul
// For C = A @ B:
//   grad_a = out_grad @ B.T
//   grad_b = A.T @ out_grad
fn matmul_backward(
    out_grad: [[f64; N]; N],
    a_data: [[f64; N]; N],
    b_data: [[f64; N]; N],
) -> ([[f64; N]; N], [[f64; N]; N]) {
    let grad_a = matmul(out_grad, transpose(b_data));
    let grad_b = matmul(transpose(a_data), out_grad);
    (grad_a, grad_b)
}

fn print_matrix(m: [[f64; N]; N]) {
    for row in m {
        for val in row {
            print!("{:8.2} ", val);
        }
        println!();
    }
}

// Element-wise addition
fn add(a: [[f64; N]; N], b: [[f64; N]; N]) -> [[f64; N]; N] {
    let mut result = [[0.0; N]; N];
    for i in 0..N {
        for j in 0..N {
            result[i][j] = a[i][j] + b[i][j];
        }
    }
    result
}

// ReLU forward: max(0, x)
fn relu(m: [[f64; N]; N]) -> [[f64; N]; N] {
    let mut result = [[0.0; N]; N];
    for i in 0..N {
        for j in 0..N {
            result[i][j] = if m[i][j] > 0.0 { m[i][j] } else { 0.0 };
        }
    }
    result
}

// ReLU backward: 1 if x > 0, else 0
fn relu_backward(out_grad: [[f64; N]; N], input: [[f64; N]; N]) -> [[f64; N]; N] {
    let mut result = [[0.0; N]; N];
    for i in 0..N {
        for j in 0..N {
            result[i][j] = if input[i][j] > 0.0 { out_grad[i][j] } else { 0.0 };
        }
    }
    result
}

// MSE Loss: mean((pred - target)²)
fn mse_loss(pred: [[f64; N]; N], target: [[f64; N]; N]) -> f64 {
    let mut sum = 0.0;
    for i in 0..N {
        for j in 0..N {
            let diff = pred[i][j] - target[i][j];
            sum += diff * diff;
        }
    }
    sum / (N * N) as f64
}

// MSE backward: 2 * (pred - target) / n
fn mse_backward(pred: [[f64; N]; N], target: [[f64; N]; N]) -> [[f64; N]; N] {
    let mut grad = [[0.0; N]; N];
    let scale = 2.0 / (N * N) as f64;
    for i in 0..N {
        for j in 0..N {
            grad[i][j] = scale * (pred[i][j] - target[i][j]);
        }
    }
    grad
}

// SGD update
fn sgd_update(weights: &mut [[f64; N]; N], grad: [[f64; N]; N], lr: f64) {
    for i in 0..N {
        for j in 0..N {
            weights[i][j] -= lr * grad[i][j];
        }
    }
}

// Simple Neural Network Training Example
// Network: output = relu(x @ weights)
// Goal: Learn weights such that output ≈ y_target
fn main() {
    // Input tensor X
    let x = [[1.0, 0.5, 0.2], 
             [0.3, 0.8, 0.1], 
             [0.6, 0.4, 0.9]];

    // Target output Y (what we want the network to learn)
    let y_target = [[0.5, 0.3, 0.2], 
                    [0.2, 0.6, 0.1], 
                    [0.4, 0.3, 0.7]];

    // Initialize weights (small random-ish values)
    let mut weights = [[0.1, 0.2, 0.3], 
                       [0.4, 0.5, 0.6], 
                       [0.7, 0.8, 0.9]];

    let lr = 0.5; // Learning rate
    let epochs = 100;

    println!("=== Simple Neural Network Training ===");
    println!("\nInput X:");
    print_matrix(x);
    println!("\nTarget Y:");
    print_matrix(y_target);
    println!("\nInitial Weights:");
    print_matrix(weights);
    

    println!("\n=== Training ===");
    for epoch in 0..epochs {
        // Forward pass: output = relu(x @ weights)
        let hidden = matmul(x, weights);
        let output = relu(hidden);

        // Compute loss
        let loss = mse_loss(output, y_target);

        // Backward pass
        let grad_output = mse_backward(output, y_target);
        let grad_hidden = relu_backward(grad_output, hidden);
        let (_, grad_weights) = matmul_backward(grad_hidden, x, weights);

        // Update weights
        sgd_update(&mut weights, grad_weights, lr);

        // Print progress
        if epoch % 10 == 0 || epoch == epochs - 1 {
            println!("Epoch {:3}: Loss = {:.6}", epoch, loss);
        }
    }

    // Final evaluation
    println!("\n=== Final Results ===");
    let final_hidden = matmul(x, weights);
    let final_output = relu(final_hidden);
    let final_loss = mse_loss(final_output, y_target);

    println!("\nLearned Weights:");
    print_matrix(weights);
    println!("\nFinal Output:");
    print_matrix(final_output);
    println!("\nTarget Y:");
    print_matrix(y_target);
    println!("\nFinal Loss: {:.6}", final_loss);
}
