module neural_network
    use matrix_ops
    use activations
    implicit none
    
    ! Simple 2-layer neural network structure
    type :: NeuralNet
        integer :: input_size
        integer :: hidden_size
        integer :: output_size
        real(8), allocatable :: W1(:,:)  ! Weights: input -> hidden
        real(8), allocatable :: b1(:,:)  ! Biases: hidden layer
        real(8), allocatable :: W2(:,:)  ! Weights: hidden -> output
        real(8), allocatable :: b2(:,:)  ! Biases: output layer
        
        ! Store intermediate values for backprop
        real(8), allocatable :: z1(:,:)  ! Hidden layer before activation
        real(8), allocatable :: a1(:,:)  ! Hidden layer after activation
        real(8), allocatable :: z2(:,:)  ! Output layer before activation
        real(8), allocatable :: a2(:,:)  ! Output layer after activation (final output)
    end type NeuralNet
    
contains
    
    ! Initialize the neural network
    subroutine init_network(net, input_size, hidden_size, output_size, seed)
        type(NeuralNet), intent(out) :: net
        integer, intent(in) :: input_size, hidden_size, output_size, seed
        
        net%input_size = input_size
        net%hidden_size = hidden_size
        net%output_size = output_size
        
        ! Allocate weights and biases
        allocate(net%W1(hidden_size, input_size))
        allocate(net%b1(hidden_size, 1))
        allocate(net%W2(output_size, hidden_size))
        allocate(net%b2(output_size, 1))
        
        ! Allocate intermediate storage
        allocate(net%z1(hidden_size, 1))
        allocate(net%a1(hidden_size, 1))
        allocate(net%z2(output_size, 1))
        allocate(net%a2(output_size, 1))
        
        ! Initialize with random weights (scaled down)
        call random_weights(net%W1, hidden_size, input_size, seed)
        call random_weights(net%W2, output_size, hidden_size, seed + 1)
        net%W1 = net%W1 * 0.5d0  ! Scale down
        net%W2 = net%W2 * 0.5d0
        
        ! Initialize biases to zero
        net%b1 = 0.0d0
        net%b2 = 0.0d0
    end subroutine init_network
    
    ! Forward propagation
    subroutine forward(net, X)
        type(NeuralNet), intent(inout) :: net
        real(8), intent(in) :: X(:,:)  ! Input: (input_size, 1)
        real(8), allocatable :: temp(:,:)
        integer :: i
        
        ! Layer 1: z1 = W1 * X + b1
        call matmul_2d(net%W1, X, net%z1, net%hidden_size, net%input_size, 1)
        do i = 1, net%hidden_size
            net%z1(i, 1) = net%z1(i, 1) + net%b1(i, 1)
        end do
        
        ! Activation: a1 = sigmoid(z1)
        call sigmoid(net%z1, net%a1, net%hidden_size, 1)
        
        ! Layer 2: z2 = W2 * a1 + b2
        call matmul_2d(net%W2, net%a1, net%z2, net%output_size, net%hidden_size, 1)
        do i = 1, net%output_size
            net%z2(i, 1) = net%z2(i, 1) + net%b2(i, 1)
        end do
        
        ! Activation: a2 = sigmoid(z2)
        call sigmoid(net%z2, net%a2, net%output_size, 1)
        
    end subroutine forward
    
    ! Backward propagation and weight update
    subroutine backward(net, X, Y, learning_rate)
        type(NeuralNet), intent(inout) :: net
        real(8), intent(in) :: X(:,:)      ! Input: (input_size, 1)
        real(8), intent(in) :: Y(:,:)      ! True output: (output_size, 1)
        real(8), intent(in) :: learning_rate
        
        real(8), allocatable :: dL_da2(:,:)      ! Loss derivative w.r.t. output
        real(8), allocatable :: da2_dz2(:,:)     ! Sigmoid derivative
        real(8), allocatable :: delta2(:,:)      ! Output layer error
        real(8), allocatable :: dW2(:,:)         ! Gradient for W2
        real(8), allocatable :: db2(:,:)         ! Gradient for b2
        
        real(8), allocatable :: delta1(:,:)      ! Hidden layer error
        real(8), allocatable :: da1_dz1(:,:)     ! Sigmoid derivative
        real(8), allocatable :: dW1(:,:)         ! Gradient for W1
        real(8), allocatable :: db1(:,:)         ! Gradient for b1
        
        real(8), allocatable :: W2_T(:,:)        ! Transpose of W2
        real(8), allocatable :: a1_T(:,:)        ! Transpose of a1
        real(8), allocatable :: X_T(:,:)         ! Transpose of X
        real(8), allocatable :: temp(:,:)
        
        integer :: i
        
        ! Allocate temporary arrays
        allocate(dL_da2(net%output_size, 1))
        allocate(da2_dz2(net%output_size, 1))
        allocate(delta2(net%output_size, 1))
        allocate(dW2(net%output_size, net%hidden_size))
        allocate(db2(net%output_size, 1))
        
        allocate(delta1(net%hidden_size, 1))
        allocate(da1_dz1(net%hidden_size, 1))
        allocate(dW1(net%hidden_size, net%input_size))
        allocate(db1(net%hidden_size, 1))
        
        allocate(W2_T(net%hidden_size, net%output_size))
        allocate(a1_T(1, net%hidden_size))
        allocate(X_T(1, net%input_size))
        allocate(temp(net%hidden_size, 1))
        
        ! === BACKPROPAGATION ===
        
        ! Output layer gradients
        call mse_derivative(net%a2, Y, dL_da2, net%output_size, 1)
        call sigmoid_derivative(net%a2, da2_dz2, net%output_size, 1)
        call elementwise_mult(dL_da2, da2_dz2, delta2, net%output_size, 1)
        
        ! Gradients for W2 and b2
        call transpose_2d(net%a1, a1_T, net%hidden_size, 1)
        call matmul_2d(delta2, a1_T, dW2, net%output_size, 1, net%hidden_size)
        db2 = delta2
        
        ! Hidden layer gradients
        call transpose_2d(net%W2, W2_T, net%output_size, net%hidden_size)
        call matmul_2d(W2_T, delta2, temp, net%hidden_size, net%output_size, 1)
        call sigmoid_derivative(net%a1, da1_dz1, net%hidden_size, 1)
        call elementwise_mult(temp, da1_dz1, delta1, net%hidden_size, 1)
        
        ! Gradients for W1 and b1
        call transpose_2d(X, X_T, net%input_size, 1)
        call matmul_2d(delta1, X_T, dW1, net%hidden_size, 1, net%input_size)
        db1 = delta1
        
        ! === GRADIENT DESCENT UPDATE ===
        
        ! Update W2, b2
        do i = 1, net%output_size
            net%b2(i, 1) = net%b2(i, 1) - learning_rate * db2(i, 1)
        end do
        net%W2 = net%W2 - learning_rate * dW2
        
        ! Update W1, b1
        do i = 1, net%hidden_size
            net%b1(i, 1) = net%b1(i, 1) - learning_rate * db1(i, 1)
        end do
        net%W1 = net%W1 - learning_rate * dW1
        
        ! Deallocate
        deallocate(dL_da2, da2_dz2, delta2, dW2, db2)
        deallocate(delta1, da1_dz1, dW1, db1)
        deallocate(W2_T, a1_T, X_T, temp)
        
    end subroutine backward
    
    ! Cleanup network
    subroutine destroy_network(net)
        type(NeuralNet), intent(inout) :: net
        
        if (allocated(net%W1)) deallocate(net%W1)
        if (allocated(net%b1)) deallocate(net%b1)
        if (allocated(net%W2)) deallocate(net%W2)
        if (allocated(net%b2)) deallocate(net%b2)
        if (allocated(net%z1)) deallocate(net%z1)
        if (allocated(net%a1)) deallocate(net%a1)
        if (allocated(net%z2)) deallocate(net%z2)
        if (allocated(net%a2)) deallocate(net%a2)
    end subroutine destroy_network
    
end module neural_network
