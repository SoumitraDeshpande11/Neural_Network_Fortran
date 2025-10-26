module neural_network_v2
    use matrix_ops
    use activations
    implicit none
    
    ! Activation function types
    integer, parameter :: ACT_SIGMOID = 1
    integer, parameter :: ACT_RELU = 2
    integer, parameter :: ACT_TANH = 3
    integer, parameter :: ACT_SOFTMAX = 4
    
    ! Loss function types
    integer, parameter :: LOSS_MSE = 1
    integer, parameter :: LOSS_CROSS_ENTROPY = 2
    
    ! Layer structure
    type :: Layer
        integer :: input_size
        integer :: output_size
        integer :: activation_type
        real(8) :: dropout_rate             ! Dropout probability (0 = no dropout)
        real(8), allocatable :: W(:,:)      ! Weights
        real(8), allocatable :: b(:,:)      ! Biases
        real(8), allocatable :: z(:,:)      ! Pre-activation
        real(8), allocatable :: a(:,:)      ! Post-activation
        real(8), allocatable :: dropout_mask(:,:)  ! Dropout mask
        real(8), allocatable :: dW(:,:)     ! Weight gradients
        real(8), allocatable :: db(:,:)     ! Bias gradients
    end type Layer
    
    ! Multi-layer neural network
    type :: NeuralNetV2
        integer :: num_layers
        integer :: loss_type
        logical :: training_mode            ! True during training (enables dropout)
        type(Layer), allocatable :: layers(:)
        real(8), allocatable :: input(:,:)  ! Store input for backprop
    end type NeuralNetV2
    
contains
    
    ! Initialize a layer
    subroutine init_layer(lyr, input_size, output_size, activation_type, dropout_rate, seed)
        type(Layer), intent(inout) :: lyr
        integer, intent(in) :: input_size, output_size, activation_type, seed
        real(8), intent(in) :: dropout_rate
        real(8) :: scale
        
        lyr%input_size = input_size
        lyr%output_size = output_size
        lyr%activation_type = activation_type
        lyr%dropout_rate = dropout_rate
        
        ! Allocate arrays
        allocate(lyr%W(output_size, input_size))
        allocate(lyr%b(output_size, 1))
        allocate(lyr%z(output_size, 1))
        allocate(lyr%a(output_size, 1))
        allocate(lyr%dropout_mask(output_size, 1))
        allocate(lyr%dW(output_size, input_size))
        allocate(lyr%db(output_size, 1))
        
        ! Xavier/He initialization
        if (activation_type == ACT_RELU) then
            ! He initialization for ReLU
            scale = sqrt(2.0d0 / dble(input_size))
        else
            ! Xavier initialization for sigmoid/tanh
            scale = sqrt(1.0d0 / dble(input_size))
        end if
        
        call random_weights(lyr%W, output_size, input_size, seed)
        lyr%W = lyr%W * scale
        lyr%b = 0.0d0
        
    end subroutine init_layer
    
    ! Initialize network with arbitrary architecture
    subroutine init_network_v2(net, layer_sizes, activations, loss_type, seed, dropout_rates)
        type(NeuralNetV2), intent(out) :: net
        integer, intent(in) :: layer_sizes(:)  ! Array: [input, hidden1, hidden2, ..., output]
        integer, intent(in) :: activations(:)  ! Activation for each layer
        integer, intent(in) :: loss_type
        integer, intent(in) :: seed
        real(8), intent(in), optional :: dropout_rates(:)  ! Dropout rate for each layer
        integer :: i, n_layers
        real(8) :: dropout_rate
        
        n_layers = size(layer_sizes) - 1  ! Number of weight layers
        net%num_layers = n_layers
        net%loss_type = loss_type
        net%training_mode = .true.
        
        allocate(net%layers(n_layers))
        allocate(net%input(layer_sizes(1), 1))
        
        ! Initialize each layer
        do i = 1, n_layers
            if (present(dropout_rates)) then
                dropout_rate = dropout_rates(i)
            else
                dropout_rate = 0.0d0
            end if
            call init_layer(net%layers(i), layer_sizes(i), layer_sizes(i+1), &
                          activations(i), dropout_rate, seed + i)
        end do
        
    end subroutine init_network_v2
    
    ! Apply activation function
    subroutine apply_activation(X, Y, m, n, activation_type)
        integer, intent(in) :: m, n, activation_type
        real(8), intent(in) :: X(m, n)
        real(8), intent(out) :: Y(m, n)
        
        select case(activation_type)
            case(ACT_SIGMOID)
                call sigmoid(X, Y, m, n)
            case(ACT_RELU)
                call relu(X, Y, m, n)
            case(ACT_TANH)
                call tanh_activation(X, Y, m, n)
            case(ACT_SOFTMAX)
                call softmax(X, Y, m, n)
            case default
                call sigmoid(X, Y, m, n)
        end select
    end subroutine apply_activation
    
    ! Apply activation derivative
    subroutine apply_activation_derivative(Z_or_A, dA, m, n, activation_type)
        integer, intent(in) :: m, n, activation_type
        real(8), intent(in) :: Z_or_A(m, n)
        real(8), intent(out) :: dA(m, n)
        
        select case(activation_type)
            case(ACT_SIGMOID)
                call sigmoid_derivative(Z_or_A, dA, m, n)  ! Needs activated values
            case(ACT_RELU)
                call relu_derivative(Z_or_A, dA, m, n)     ! Needs pre-activation
            case(ACT_TANH)
                call tanh_derivative(Z_or_A, dA, m, n)     ! Needs activated values
            case(ACT_SOFTMAX)
                ! For softmax + cross-entropy, derivative is handled differently
                dA = 1.0d0
            case default
                call sigmoid_derivative(Z_or_A, dA, m, n)
        end select
    end subroutine apply_activation_derivative
    
    ! Apply dropout to a layer
    subroutine apply_dropout(net, layer_idx)
        type(NeuralNetV2), intent(inout) :: net
        integer, intent(in) :: layer_idx
        integer :: i
        real(8) :: r, scale
        
        if (.not. net%training_mode .or. net%layers(layer_idx)%dropout_rate < 1.0d-6) then
            net%layers(layer_idx)%dropout_mask = 1.0d0
            return
        end if
        
        scale = 1.0d0 / (1.0d0 - net%layers(layer_idx)%dropout_rate)
        
        do i = 1, net%layers(layer_idx)%output_size
            call random_number(r)
            if (r > net%layers(layer_idx)%dropout_rate) then
                net%layers(layer_idx)%dropout_mask(i, 1) = scale
            else
                net%layers(layer_idx)%dropout_mask(i, 1) = 0.0d0
            end if
            net%layers(layer_idx)%a(i, 1) = net%layers(layer_idx)%a(i, 1) * &
                                           net%layers(layer_idx)%dropout_mask(i, 1)
        end do
    end subroutine apply_dropout
    
    ! Forward propagation through the network
    subroutine forward_v2(net, X)
        type(NeuralNetV2), intent(inout) :: net
        real(8), intent(in) :: X(:,:)
        integer :: i, layer_idx
        real(8), allocatable :: input_to_layer(:,:)
        
        ! Store input
        net%input = X
        
        ! First layer
        call matmul_2d(net%layers(1)%W, X, net%layers(1)%z, &
                      net%layers(1)%output_size, net%layers(1)%input_size, 1)
        do i = 1, net%layers(1)%output_size
            net%layers(1)%z(i, 1) = net%layers(1)%z(i, 1) + net%layers(1)%b(i, 1)
        end do
        call apply_activation(net%layers(1)%z, net%layers(1)%a, &
                            net%layers(1)%output_size, 1, net%layers(1)%activation_type)
        call apply_dropout(net, 1)
        
        ! Subsequent layers
        do layer_idx = 2, net%num_layers
            call matmul_2d(net%layers(layer_idx)%W, net%layers(layer_idx-1)%a, &
                          net%layers(layer_idx)%z, &
                          net%layers(layer_idx)%output_size, &
                          net%layers(layer_idx)%input_size, 1)
            do i = 1, net%layers(layer_idx)%output_size
                net%layers(layer_idx)%z(i, 1) = net%layers(layer_idx)%z(i, 1) + &
                                                 net%layers(layer_idx)%b(i, 1)
            end do
            call apply_activation(net%layers(layer_idx)%z, net%layers(layer_idx)%a, &
                                net%layers(layer_idx)%output_size, 1, &
                                net%layers(layer_idx)%activation_type)
            call apply_dropout(net, layer_idx)
        end do
        
    end subroutine forward_v2
    
    ! Backward propagation through the network
    subroutine backward_v2(net, Y_true, learning_rate)
        type(NeuralNetV2), intent(inout) :: net
        real(8), intent(in) :: Y_true(:,:)
        real(8), intent(in) :: learning_rate
        
        real(8), allocatable :: delta(:,:), dA(:,:), prev_delta(:,:)
        real(8), allocatable :: W_T(:,:), a_T(:,:), input_T(:,:)
        integer :: i, layer_idx, m, n
        
        ! Output layer gradient
        layer_idx = net%num_layers
        m = net%layers(layer_idx)%output_size
        allocate(delta(m, 1))
        allocate(dA(m, 1))
        
        ! Compute initial delta based on loss function
        if (net%loss_type == LOSS_MSE) then
            call mse_derivative(net%layers(layer_idx)%a, Y_true, delta, m, 1)
            call apply_activation_derivative(net%layers(layer_idx)%a, dA, m, 1, &
                                            net%layers(layer_idx)%activation_type)
            call elementwise_mult(delta, dA, delta, m, 1)
        else if (net%loss_type == LOSS_CROSS_ENTROPY) then
            ! For softmax + cross-entropy, gradient is just (y_pred - y_true)
            call cross_entropy_derivative(net%layers(layer_idx)%a, Y_true, delta, m, 1)
        end if
        
        ! Apply dropout mask (backprop through dropout)
        do i = 1, m
            delta(i, 1) = delta(i, 1) * net%layers(layer_idx)%dropout_mask(i, 1)
        end do
        
        ! Backpropagate through layers
        do layer_idx = net%num_layers, 1, -1
            m = net%layers(layer_idx)%output_size
            n = net%layers(layer_idx)%input_size
            
            ! Compute gradients
            allocate(a_T(1, n))
            if (layer_idx == 1) then
                call transpose_2d(net%input, a_T, n, 1)
            else
                deallocate(a_T)
                allocate(a_T(1, n))
                call transpose_2d(net%layers(layer_idx-1)%a, a_T, n, 1)
            end if
            
            call matmul_2d(delta, a_T, net%layers(layer_idx)%dW, m, 1, n)
            net%layers(layer_idx)%db = delta
            
            ! Propagate delta to previous layer (if not first layer)
            if (layer_idx > 1) then
                allocate(W_T(n, m))
                allocate(prev_delta(n, 1))
                call transpose_2d(net%layers(layer_idx)%W, W_T, m, n)
                call matmul_2d(W_T, delta, prev_delta, n, m, 1)
                
                ! Apply activation derivative
                deallocate(dA)
                allocate(dA(n, 1))
                if (net%layers(layer_idx-1)%activation_type == ACT_RELU) then
                    call apply_activation_derivative(net%layers(layer_idx-1)%z, dA, n, 1, &
                                                     net%layers(layer_idx-1)%activation_type)
                else
                    call apply_activation_derivative(net%layers(layer_idx-1)%a, dA, n, 1, &
                                                     net%layers(layer_idx-1)%activation_type)
                end if
                call elementwise_mult(prev_delta, dA, prev_delta, n, 1)
                
                ! Apply dropout mask
                do i = 1, n
                    prev_delta(i, 1) = prev_delta(i, 1) * net%layers(layer_idx-1)%dropout_mask(i, 1)
                end do
                
                deallocate(delta, W_T)
                allocate(delta(n, 1))
                delta = prev_delta
                deallocate(prev_delta)
            end if
            
            deallocate(a_T)
        end do
        
        ! Update weights and biases
        do layer_idx = 1, net%num_layers
            net%layers(layer_idx)%W = net%layers(layer_idx)%W - &
                                     learning_rate * net%layers(layer_idx)%dW
            net%layers(layer_idx)%b = net%layers(layer_idx)%b - &
                                     learning_rate * net%layers(layer_idx)%db
        end do
        
        deallocate(delta, dA)
        
    end subroutine backward_v2
    
    ! Get output
    function get_output(net) result(output)
        type(NeuralNetV2), intent(in) :: net
        real(8), allocatable :: output(:,:)
        
        allocate(output(net%layers(net%num_layers)%output_size, 1))
        output = net%layers(net%num_layers)%a
    end function get_output
    
    ! Calculate loss
    function calculate_loss(net, Y_true) result(loss)
        type(NeuralNetV2), intent(in) :: net
        real(8), intent(in) :: Y_true(:,:)
        real(8) :: loss
        integer :: m, n
        
        m = net%layers(net%num_layers)%output_size
        n = 1
        
        if (net%loss_type == LOSS_MSE) then
            loss = mse_loss(net%layers(net%num_layers)%a, Y_true, m, n)
        else if (net%loss_type == LOSS_CROSS_ENTROPY) then
            loss = cross_entropy_loss(net%layers(net%num_layers)%a, Y_true, m, n)
        else
            loss = mse_loss(net%layers(net%num_layers)%a, Y_true, m, n)
        end if
    end function calculate_loss
    
    ! Cleanup network
    subroutine destroy_network_v2(net)
        type(NeuralNetV2), intent(inout) :: net
        integer :: i
        
        do i = 1, net%num_layers
            if (allocated(net%layers(i)%W)) deallocate(net%layers(i)%W)
            if (allocated(net%layers(i)%b)) deallocate(net%layers(i)%b)
            if (allocated(net%layers(i)%z)) deallocate(net%layers(i)%z)
            if (allocated(net%layers(i)%a)) deallocate(net%layers(i)%a)
            if (allocated(net%layers(i)%dropout_mask)) deallocate(net%layers(i)%dropout_mask)
            if (allocated(net%layers(i)%dW)) deallocate(net%layers(i)%dW)
            if (allocated(net%layers(i)%db)) deallocate(net%layers(i)%db)
        end do
        
        if (allocated(net%layers)) deallocate(net%layers)
        if (allocated(net%input)) deallocate(net%input)
    end subroutine destroy_network_v2
    
end module neural_network_v2
