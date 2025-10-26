# Neural Network in Fortran

A from-scratch implementation of a neural network in Fortran, built to understand how AI/ML was done in the early days. Features everything from basic backpropagation to advanced optimization techniques!

## Overview

This project implements a complete neural network framework in Fortran 90, progressing through 4 phases:
- **Phase 1**: Core foundation (basic 2-layer network)
- **Phase 2**: Enhanced training (multi-layer, multiple activations)
- **Phase 3**: Optimization & regularization (momentum, dropout, L2)
- **Phase 4**: Production features (save/load, metrics)

---

## Phase 1: Core Foundation ✅

**What's implemented:**
- Matrix operations (dot product, transpose, element-wise operations)
- Sigmoid activation function and its derivative
- 2-layer feedforward neural network (input → hidden → output)
- Forward propagation
- Backpropagation (manual gradient computation)
- Gradient descent optimizer
- Mean Squared Error (MSE) loss

**Test Problem:** XOR Gate (classic non-linearly separable problem)

---

## Phase 2: Enhanced Training ✅

**What's implemented:**
- **Arbitrary depth networks** - Any number of layers with configurable sizes
- **Multiple activation functions**:
  - ReLU (Rectified Linear Unit)
  - Tanh (Hyperbolic Tangent)
  - Softmax (for multi-class classification)
- **Cross-entropy loss** - For proper classification tasks
- **Xavier/He initialization** - Better weight initialization for faster convergence
- **Flexible architecture** - Mix different activations per layer

**Test Problem:** 3-class spatial classification

---

## Phase 3 & 4: Advanced Features ✅

**Phase 3 - Optimization & Regularization:**
- **Momentum optimizer** - Accelerated gradient descent with velocity
- **L2 regularization** - Weight decay to prevent overfitting
- **Dropout** - Random neuron dropout during training for better generalization

**Phase 4 - Production Features:**
- **Save/Load models** - Persist trained networks to binary files
- **Performance metrics**:
  - Accuracy
  - Precision (per-class)
  - Recall (per-class)
  - F1-Score (per-class)

**Test Problem:** 4-class quadrant classification

---

## Project Structure

```
Neural_Network_Fortran/
├── matrix_ops.f90          # Matrix/vector operations
├── activations.f90         # Activation functions & loss functions
├── neural_network.f90      # Phase 1: Basic 2-layer network
├── neural_network_v2.f90   # Phase 2-4: Advanced multi-layer network
├── optimizer.f90           # Phase 3: SGD and Momentum optimizers
├── metrics.f90             # Phase 4: Performance metrics
├── model_io.f90            # Phase 4: Save/load functionality
├── main.f90                # Phase 1 demo (XOR)
├── main_phase2.f90         # Phase 2 demo (3-class)
├── main_phase3_4.f90       # Phase 3&4 demo (4-class)
├── Makefile                # Build system
└── README.md               # This file
```

---

## How to Build & Run

### Prerequisites
- `gfortran` compiler (GNU Fortran)

### Build All
```bash
make
```

### Run Individual Phases

**Phase 1 - XOR Problem (Basic Network):**
```bash
make run
# or
./neural_net
```

**Phase 2 - Multi-Class Classification:**
```bash
make run2
# or
./neural_net_phase2
```

**Phase 3 & 4 - Advanced Features:**
```bash
make run3
# or
./neural_net_phase3_4
```

### Clean Build Files
```bash
make clean
```

---

## Example Output

### Phase 1 Results (XOR):
```
Input: [0, 0] | Prediction: ~0.01 | True: 0  ✓
Input: [0, 1] | Prediction: ~0.99 | True: 1  ✓
Input: [1, 0] | Prediction: ~0.99 | True: 1  ✓
Input: [1, 1] | Prediction: ~0.01 | True: 0  ✓
```

### Phase 3 & 4 Results (4-Class):
```
Test Set Accuracy: 100.00%

Class 0: Precision=1.0000, Recall=1.0000, F1=1.0000
Class 1: Precision=1.0000, Recall=1.0000, F1=1.0000
Class 2: Precision=1.0000, Recall=1.0000, F1=1.0000
Class 3: Precision=1.0000, Recall=1.0000, F1=1.0000

✓ Model successfully saved and loaded!
```

---

## Features Summary

| Feature | Phase 1 | Phase 2 | Phase 3 & 4 |
|---------|---------|---------|-------------|
| Matrix Operations | ✅ | ✅ | ✅ |
| Backpropagation | ✅ | ✅ | ✅ |
| Sigmoid Activation | ✅ | ✅ | ✅ |
| ReLU Activation | ❌ | ✅ | ✅ |
| Tanh Activation | ❌ | ✅ | ✅ |
| Softmax + Cross-Entropy | ❌ | ✅ | ✅ |
| Multi-Layer Support | ❌ | ✅ | ✅ |
| Xavier/He Initialization | ❌ | ✅ | ✅ |
| Momentum Optimizer | ❌ | ❌ | ✅ |
| L2 Regularization | ❌ | ❌ | ✅ |
| Dropout | ❌ | ❌ | ✅ |
| Save/Load Models | ❌ | ❌ | ✅ |
| Performance Metrics | ❌ | ❌ | ✅ |

---

## Key Algorithms Implemented

### Backpropagation (Manual Implementation)
- Chain rule for gradient computation
- Layer-by-layer gradient propagation
- No automatic differentiation - all done by hand!

### Optimizers
- **SGD**: Basic gradient descent with learning rate
- **Momentum**: Velocity-based acceleration (beta = 0.9)

### Regularization
- **L2**: Weight decay penalty (lambda = 0.0001)
- **Dropout**: Random neuron masking (20% rate)

### Weight Initialization
- **Xavier**: For sigmoid/tanh → `scale = sqrt(1/n_in)`
- **He**: For ReLU → `scale = sqrt(2/n_in)`

---

## Historical Context

This project recreates neural networks as they were built in the 1960s-1990s:
- **No automatic differentiation** - All gradients computed manually
- **No GPU acceleration** - Pure CPU matrix operations
- **No frameworks** - Everything from scratch
- **Classic algorithms** - Backpropagation, momentum, dropout

Researchers like Frank Rosenblatt, Paul Werbos, and Geoffrey Hinton would have used similar approaches in Fortran!

---

## Learning Objectives

✅ Understand backpropagation at a fundamental level  
✅ Implement gradient descent from scratch  
✅ Learn how activation functions work  
✅ Master regularization techniques  
✅ Appreciate modern deep learning frameworks!

---

## Future Extensions (Not Implemented)

- Convolutional layers
- Recurrent layers (LSTM/GRU)
- Adam optimizer
- Batch normalization
- Data augmentation
- GPU acceleration with CUDA Fortran

---

*Built for educational purposes - exploring the roots of neural networks!*

**Author**: A journey back to the foundations of AI  
**Date**: October 2025
