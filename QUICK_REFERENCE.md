# Quick Reference Guide

## Project Statistics

**Total Source Files**: 11 Fortran modules + 3 demo programs  
**Total Lines of Code**: ~1,500 lines  
**Model File Size**: 3.6 KB (saved network)

## Quick Commands

```bash
# Build everything
make

# Run Phase 1 (XOR - Basic Network)
./neural_net

# Run Phase 2 (3-Class - Multi-Layer)
./neural_net_phase2

# Run Phase 3 & 4 (4-Class - Advanced Features)
./neural_net_phase3_4

# Clean all build files
make clean
```

## Module Overview

### Core Modules
- **`matrix_ops.f90`** (2.9 KB) - Matrix operations (matmul, transpose, elementwise)
- **`activations.f90`** (5.5 KB) - Sigmoid, ReLU, Tanh, Softmax + loss functions

### Phase 1 Modules
- **`neural_network.f90`** (7.1 KB) - Basic 2-layer network with fixed architecture

### Phase 2+ Modules
- **`neural_network_v2.f90`** (14 KB) - Advanced multi-layer network with dropout

### Phase 3 Modules
- **`optimizer.f90`** (3.4 KB) - SGD and Momentum optimizers with L2 regularization

### Phase 4 Modules
- **`metrics.f90`** (3.5 KB) - Accuracy, Precision, Recall, F1-Score
- **`model_io.f90`** (3.5 KB) - Save/Load model weights

### Demo Programs
- **`main.f90`** (3.4 KB) - Phase 1 demo (XOR problem)
- **`main_phase2.f90`** (5.1 KB) - Phase 2 demo (3-class classification)
- **`main_phase3_4.f90`** (9.5 KB) - Phase 3&4 demo (4-class with all features)

## Key Parameters

### Phase 1 (XOR)
```fortran
Architecture: 2 -> 4 -> 1
Activation: Sigmoid
Loss: MSE
Optimizer: SGD
Learning Rate: 0.5
Epochs: 10,000
```

### Phase 2 (3-Class)
```fortran
Architecture: 2 -> 8 -> 6 -> 3
Activations: ReLU -> ReLU -> Softmax
Loss: Cross-Entropy
Optimizer: SGD
Weight Init: He/Xavier
Learning Rate: 0.01
Epochs: 5,000
```

### Phase 3 & 4 (4-Class)
```fortran
Architecture: 2 -> 16 -> 8 -> 4
Activations: ReLU -> ReLU -> Softmax
Loss: Cross-Entropy
Optimizer: Momentum (beta=0.9)
L2 Regularization: lambda=0.0001
Dropout: [0.2, 0.2, 0.0]
Learning Rate: 0.01
Epochs: 3,000
```

## Performance Results

| Phase | Problem | Architecture | Accuracy | Convergence |
|-------|---------|--------------|----------|-------------|
| 1 | XOR | 2→4→1 | ~100% | ~10K epochs |
| 2 | 3-Class | 2→8→6→3 | 100% | ~2K epochs |
| 3&4 | 4-Class | 2→16→8→4 | 100% | ~400 epochs |

## Features Checklist

### Phase 1 ✅
- [x] Matrix operations
- [x] Sigmoid activation
- [x] 2-layer network
- [x] Backpropagation
- [x] SGD optimizer
- [x] MSE loss

### Phase 2 ✅
- [x] Multi-layer support
- [x] ReLU activation
- [x] Tanh activation
- [x] Softmax activation
- [x] Cross-entropy loss
- [x] Xavier/He initialization
- [x] Flexible architecture

### Phase 3 ✅
- [x] Momentum optimizer
- [x] L2 regularization
- [x] Dropout regularization

### Phase 4 ✅
- [x] Save model
- [x] Load model
- [x] Accuracy metric
- [x] Precision metric
- [x] Recall metric
- [x] F1-Score metric

## Code Snippets

### Create a Network
```fortran
! Define architecture
integer :: layer_sizes(4) = [2, 16, 8, 4]
integer :: activations(3) = [ACT_RELU, ACT_RELU, ACT_SOFTMAX]
real(8) :: dropout_rates(3) = [0.2d0, 0.2d0, 0.0d0]

! Initialize
call init_network_v2(net, layer_sizes, activations, &
                     LOSS_CROSS_ENTROPY, seed, dropout_rates)
```

### Training Loop
```fortran
net%training_mode = .true.
do epoch = 1, max_epochs
    call forward_v2(net, X)
    loss = calculate_loss(net, Y)
    call backward_v2(net, Y, learning_rate)
    call optimizer_step(opt, net%layers(i)%W, net%layers(i)%b, &
                       net%layers(i)%dW, net%layers(i)%db, i, m, n)
end do
```

### Save/Load Model
```fortran
! Save
call save_model(net, "my_model.bin")

! Load
call load_model(loaded_net, "my_model.bin")
```

### Evaluate Metrics
```fortran
accuracy = calculate_accuracy(predictions, targets, n_samples, n_classes)
precision = calculate_precision(predictions, targets, n_samples, n_classes, class_idx)
recall = calculate_recall(predictions, targets, n_samples, n_classes, class_idx)
f1 = calculate_f1(precision, recall)
```

## Tips & Tricks

1. **Debugging**: Use smaller learning rates if loss explodes
2. **Convergence**: Increase hidden layer sizes for complex problems
3. **Regularization**: Use dropout (0.2-0.5) to prevent overfitting
4. **Initialization**: Use He for ReLU, Xavier for sigmoid/tanh
5. **Testing**: Set `net%training_mode = .false.` to disable dropout

## Architecture Guidelines

- **Input layer**: Match your feature dimensions
- **Hidden layers**: Start with 2-3 layers, 4-32 neurons each
- **Output layer**: Match number of classes
- **Activations**: ReLU for hidden, Softmax for multi-class output
- **Loss**: MSE for regression, Cross-Entropy for classification

---

**Happy Learning!** 🧠🚀
