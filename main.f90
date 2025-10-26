program neural_network_demo
    use neural_network
    use activations
    implicit none
    
    type(NeuralNet) :: net
    real(8) :: X_train(2, 4)    ! 4 training samples, 2 inputs each
    real(8) :: Y_train(1, 4)    ! 4 training samples, 1 output each
    real(8) :: X(2, 1)          ! Single input
    real(8) :: Y(1, 1)          ! Single output
    real(8) :: loss, learning_rate
    integer :: epoch, max_epochs, sample, num_samples
    integer :: input_size, hidden_size, output_size
    
    ! XOR Problem Dataset
    ! Input: [x1, x2], Output: [x1 XOR x2]
    X_train(:, 1) = [0.0d0, 0.0d0]
    Y_train(:, 1) = [0.0d0]
    
    X_train(:, 2) = [0.0d0, 1.0d0]
    Y_train(:, 2) = [1.0d0]
    
    X_train(:, 3) = [1.0d0, 0.0d0]
    Y_train(:, 3) = [1.0d0]
    
    X_train(:, 4) = [1.0d0, 1.0d0]
    Y_train(:, 4) = [0.0d0]
    
    ! Network architecture
    input_size = 2
    hidden_size = 4
    output_size = 1
    
    ! Training parameters
    learning_rate = 0.5d0
    max_epochs = 10000
    num_samples = 4
    
    print *, "=========================================="
    print *, "   Neural Network in Fortran - Phase 1   "
    print *, "=========================================="
    print *, ""
    print *, "Problem: XOR Gate Learning"
    print *, "Architecture: 2 -> 4 -> 1"
    print *, "Activation: Sigmoid"
    print *, "Loss: Mean Squared Error"
    print *, "Optimizer: Gradient Descent"
    print *, "Learning Rate:", learning_rate
    print *, "Max Epochs:", max_epochs
    print *, ""
    
    ! Initialize network
    call init_network(net, input_size, hidden_size, output_size, 12345)
    
    print *, "Training started..."
    print *, ""
    
    ! Training loop
    do epoch = 1, max_epochs
        loss = 0.0d0
        
        ! Train on each sample
        do sample = 1, num_samples
            X(:, 1) = X_train(:, sample)
            Y(:, 1) = Y_train(:, sample)
            
            ! Forward pass
            call forward(net, X)
            
            ! Calculate loss
            loss = loss + mse_loss(net%a2, Y, output_size, 1)
            
            ! Backward pass and update weights
            call backward(net, X, Y, learning_rate)
        end do
        
        ! Average loss
        loss = loss / dble(num_samples)
        
        ! Print progress every 1000 epochs
        if (mod(epoch, 1000) == 0 .or. epoch == 1) then
            print '(A,I6,A,F10.6)', "Epoch ", epoch, " | Loss: ", loss
        end if
        
        ! Early stopping if loss is very small
        if (loss < 1.0d-6) then
            print *, ""
            print *, "Early stopping: Loss < 1e-6"
            print '(A,I6)', "Converged at epoch: ", epoch
            exit
        end if
    end do
    
    print *, ""
    print *, "Training completed!"
    print *, ""
    print *, "=========================================="
    print *, "Testing the trained network:"
    print *, "=========================================="
    print *, ""
    
    ! Test the network
    do sample = 1, num_samples
        X(:, 1) = X_train(:, sample)
        call forward(net, X)
        
        print '(A,F3.0,A,F3.0,A,F8.5,A,F3.0)', &
            "Input: [", X(1,1), ", ", X(2,1), "] | Prediction: ", &
            net%a2(1,1), " | True: ", Y_train(1, sample)
    end do
    
    print *, ""
    print *, "=========================================="
    
    ! Cleanup
    call destroy_network(net)
    
end program neural_network_demo
