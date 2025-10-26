module optimizer
    implicit none
    
    ! Optimizer types
    integer, parameter :: OPT_SGD = 1
    integer, parameter :: OPT_MOMENTUM = 2
    
    ! Optimizer state for momentum
    type :: OptimizerState
        integer :: optimizer_type
        real(8) :: learning_rate
        real(8) :: momentum
        real(8) :: l2_reg
        real(8), allocatable :: velocity_W(:,:,:)  ! Velocity for weights
        real(8), allocatable :: velocity_b(:,:,:)  ! Velocity for biases
        integer :: num_layers
    end type OptimizerState
    
contains
    
    ! Initialize optimizer state
    subroutine init_optimizer(opt, num_layers, layer_shapes, optimizer_type, &
                              learning_rate, momentum, l2_reg)
        type(OptimizerState), intent(out) :: opt
        integer, intent(in) :: num_layers
        integer, intent(in) :: layer_shapes(num_layers, 2)  ! (output_size, input_size) for each layer
        integer, intent(in) :: optimizer_type
        real(8), intent(in) :: learning_rate, momentum, l2_reg
        integer :: i
        
        opt%optimizer_type = optimizer_type
        opt%learning_rate = learning_rate
        opt%momentum = momentum
        opt%l2_reg = l2_reg
        opt%num_layers = num_layers
        
        if (optimizer_type == OPT_MOMENTUM) then
            allocate(opt%velocity_W(num_layers, maxval(layer_shapes(:,1)), maxval(layer_shapes(:,2))))
            allocate(opt%velocity_b(num_layers, maxval(layer_shapes(:,1)), 1))
            opt%velocity_W = 0.0d0
            opt%velocity_b = 0.0d0
        end if
    end subroutine init_optimizer
    
    ! Update weights with selected optimizer
    subroutine optimizer_step(opt, W, b, dW, db, layer_idx, m, n)
        type(OptimizerState), intent(inout) :: opt
        real(8), intent(inout) :: W(:,:), b(:,:)
        real(8), intent(in) :: dW(:,:), db(:,:)
        integer, intent(in) :: layer_idx, m, n
        integer :: i, j
        
        if (opt%optimizer_type == OPT_SGD) then
            ! Standard SGD with L2 regularization
            do i = 1, m
                do j = 1, n
                    W(i, j) = W(i, j) - opt%learning_rate * (dW(i, j) + opt%l2_reg * W(i, j))
                end do
            end do
            b = b - opt%learning_rate * db
            
        else if (opt%optimizer_type == OPT_MOMENTUM) then
            ! Momentum-based update with L2 regularization
            do i = 1, m
                do j = 1, n
                    opt%velocity_W(layer_idx, i, j) = opt%momentum * opt%velocity_W(layer_idx, i, j) + &
                                                      opt%learning_rate * (dW(i, j) + opt%l2_reg * W(i, j))
                    W(i, j) = W(i, j) - opt%velocity_W(layer_idx, i, j)
                end do
            end do
            
            do i = 1, m
                opt%velocity_b(layer_idx, i, 1) = opt%momentum * opt%velocity_b(layer_idx, i, 1) + &
                                                  opt%learning_rate * db(i, 1)
                b(i, 1) = b(i, 1) - opt%velocity_b(layer_idx, i, 1)
            end do
        end if
    end subroutine optimizer_step
    
    ! Cleanup optimizer
    subroutine destroy_optimizer(opt)
        type(OptimizerState), intent(inout) :: opt
        
        if (allocated(opt%velocity_W)) deallocate(opt%velocity_W)
        if (allocated(opt%velocity_b)) deallocate(opt%velocity_b)
    end subroutine destroy_optimizer
    
end module optimizer
