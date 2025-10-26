module activations
    implicit none
    
contains
    
    ! Sigmoid activation function
    subroutine sigmoid(X, Y, m, n)
        integer, intent(in) :: m, n
        real(8), intent(in) :: X(m, n)
        real(8), intent(out) :: Y(m, n)
        integer :: i, j
        
        do i = 1, m
            do j = 1, n
                Y(i, j) = 1.0d0 / (1.0d0 + exp(-X(i, j)))
            end do
        end do
    end subroutine sigmoid
    
    ! Sigmoid derivative: sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x))
    ! Input is the OUTPUT of sigmoid (not original x)
    subroutine sigmoid_derivative(Y, dY, m, n)
        integer, intent(in) :: m, n
        real(8), intent(in) :: Y(m, n)  ! Already sigmoid-activated values
        real(8), intent(out) :: dY(m, n)
        integer :: i, j
        
        do i = 1, m
            do j = 1, n
                dY(i, j) = Y(i, j) * (1.0d0 - Y(i, j))
            end do
        end do
    end subroutine sigmoid_derivative
    
    ! ReLU activation function: max(0, x)
    subroutine relu(X, Y, m, n)
        integer, intent(in) :: m, n
        real(8), intent(in) :: X(m, n)
        real(8), intent(out) :: Y(m, n)
        integer :: i, j
        
        do i = 1, m
            do j = 1, n
                Y(i, j) = max(0.0d0, X(i, j))
            end do
        end do
    end subroutine relu
    
    ! ReLU derivative: 1 if x > 0, else 0
    ! Input is the pre-activation value (z)
    subroutine relu_derivative(Z, dY, m, n)
        integer, intent(in) :: m, n
        real(8), intent(in) :: Z(m, n)  ! Pre-activation values
        real(8), intent(out) :: dY(m, n)
        integer :: i, j
        
        do i = 1, m
            do j = 1, n
                if (Z(i, j) > 0.0d0) then
                    dY(i, j) = 1.0d0
                else
                    dY(i, j) = 0.0d0
                end if
            end do
        end do
    end subroutine relu_derivative
    
    ! Tanh activation function
    subroutine tanh_activation(X, Y, m, n)
        integer, intent(in) :: m, n
        real(8), intent(in) :: X(m, n)
        real(8), intent(out) :: Y(m, n)
        integer :: i, j
        
        do i = 1, m
            do j = 1, n
                Y(i, j) = tanh(X(i, j))
            end do
        end do
    end subroutine tanh_activation
    
    ! Tanh derivative: 1 - tanh(x)^2
    ! Input is the OUTPUT of tanh (not original x)
    subroutine tanh_derivative(Y, dY, m, n)
        integer, intent(in) :: m, n
        real(8), intent(in) :: Y(m, n)  ! Already tanh-activated values
        real(8), intent(out) :: dY(m, n)
        integer :: i, j
        
        do i = 1, m
            do j = 1, n
                dY(i, j) = 1.0d0 - Y(i, j)**2
            end do
        end do
    end subroutine tanh_derivative
    
    ! Mean Squared Error loss
    function mse_loss(Y_pred, Y_true, m, n) result(loss)
        integer, intent(in) :: m, n
        real(8), intent(in) :: Y_pred(m, n), Y_true(m, n)
        real(8) :: loss
        integer :: i, j
        
        loss = 0.0d0
        do i = 1, m
            do j = 1, n
                loss = loss + (Y_pred(i, j) - Y_true(i, j))**2
            end do
        end do
        loss = loss / dble(m * n)
    end function mse_loss
    
    ! Derivative of MSE: 2 * (Y_pred - Y_true) / n
    subroutine mse_derivative(Y_pred, Y_true, dL, m, n)
        integer, intent(in) :: m, n
        real(8), intent(in) :: Y_pred(m, n), Y_true(m, n)
        real(8), intent(out) :: dL(m, n)
        integer :: i, j
        
        do i = 1, m
            do j = 1, n
                dL(i, j) = 2.0d0 * (Y_pred(i, j) - Y_true(i, j)) / dble(m * n)
            end do
        end do
    end subroutine mse_derivative
    
    ! Softmax activation (for multi-class classification)
    subroutine softmax(X, Y, m, n)
        integer, intent(in) :: m, n
        real(8), intent(in) :: X(m, n)
        real(8), intent(out) :: Y(m, n)
        integer :: i, j
        real(8) :: max_val, sum_exp
        
        do j = 1, n
            ! Find max for numerical stability
            max_val = maxval(X(:, j))
            
            ! Compute exp and sum
            sum_exp = 0.0d0
            do i = 1, m
                Y(i, j) = exp(X(i, j) - max_val)
                sum_exp = sum_exp + Y(i, j)
            end do
            
            ! Normalize
            do i = 1, m
                Y(i, j) = Y(i, j) / sum_exp
            end do
        end do
    end subroutine softmax
    
    ! Cross-entropy loss (for classification)
    function cross_entropy_loss(Y_pred, Y_true, m, n) result(loss)
        integer, intent(in) :: m, n
        real(8), intent(in) :: Y_pred(m, n), Y_true(m, n)
        real(8) :: loss
        integer :: i, j
        real(8), parameter :: epsilon = 1.0d-10
        
        loss = 0.0d0
        do i = 1, m
            do j = 1, n
                if (Y_true(i, j) > 0.5d0) then
                    loss = loss - log(Y_pred(i, j) + epsilon)
                end if
            end do
        end do
        loss = loss / dble(n)
    end function cross_entropy_loss
    
    ! Derivative of cross-entropy with softmax: Y_pred - Y_true
    subroutine cross_entropy_derivative(Y_pred, Y_true, dL, m, n)
        integer, intent(in) :: m, n
        real(8), intent(in) :: Y_pred(m, n), Y_true(m, n)
        real(8), intent(out) :: dL(m, n)
        integer :: i, j
        
        do i = 1, m
            do j = 1, n
                dL(i, j) = (Y_pred(i, j) - Y_true(i, j)) / dble(n)
            end do
        end do
    end subroutine cross_entropy_derivative
    
end module activations
