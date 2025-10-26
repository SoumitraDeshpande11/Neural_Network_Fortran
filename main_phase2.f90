program phase2_demo
    use neural_network_v2
    use activations
    implicit none
    
    type(NeuralNetV2) :: net
    real(8) :: X_train(2, 8)    ! 8 training samples, 2 features
    real(8) :: Y_train(3, 8)    ! 8 training samples, 3 classes (one-hot)
    real(8) :: X(2, 1)          ! Single input
    real(8) :: Y(3, 1)          ! Single output
    real(8) :: loss, learning_rate
    real(8), allocatable :: output(:,:)
    integer :: epoch, max_epochs, sample, num_samples
    integer :: layer_sizes(4)   ! Network architecture
    integer :: layer_activations(3)   ! Activation functions per layer
    integer :: predicted_class, true_class, correct_predictions
    real(8) :: accuracy
    
    ! 3-class classification problem (simple circular regions)
    ! Class 0: Near origin
    ! Class 1: Upper region
    ! Class 2: Right region
    
    ! Class 0 samples (near origin)
    X_train(:, 1) = [0.1d0, 0.1d0]
    Y_train(:, 1) = [1.0d0, 0.0d0, 0.0d0]
    
    X_train(:, 2) = [-0.1d0, -0.1d0]
    Y_train(:, 2) = [1.0d0, 0.0d0, 0.0d0]
    
    ! Class 1 samples (upper region)
    X_train(:, 3) = [0.0d0, 0.9d0]
    Y_train(:, 3) = [0.0d0, 1.0d0, 0.0d0]
    
    X_train(:, 4) = [0.2d0, 0.8d0]
    Y_train(:, 4) = [0.0d0, 1.0d0, 0.0d0]
    
    X_train(:, 5) = [-0.2d0, 0.85d0]
    Y_train(:, 5) = [0.0d0, 1.0d0, 0.0d0]
    
    ! Class 2 samples (right region)
    X_train(:, 6) = [0.9d0, 0.0d0]
    Y_train(:, 6) = [0.0d0, 0.0d0, 1.0d0]
    
    X_train(:, 7) = [0.8d0, 0.2d0]
    Y_train(:, 7) = [0.0d0, 0.0d0, 1.0d0]
    
    X_train(:, 8) = [0.85d0, -0.2d0]
    Y_train(:, 8) = [0.0d0, 0.0d0, 1.0d0]
    
    ! Network architecture: 2 -> 8 -> 6 -> 3
    layer_sizes = [2, 8, 6, 3]
    
    ! Activation functions: ReLU -> ReLU -> Softmax
    layer_activations(1) = ACT_RELU
    layer_activations(2) = ACT_RELU
    layer_activations(3) = ACT_SOFTMAX
    
    ! Training parameters
    learning_rate = 0.01d0
    max_epochs = 5000
    num_samples = 8
    
    print *, "=========================================="
    print *, "   Neural Network Phase 2 - Multi-Layer  "
    print *, "=========================================="
    print *, ""
    print *, "Problem: 3-Class Classification"
    print *, "Architecture: 2 -> 8 -> 6 -> 3"
    print *, "Activations: ReLU -> ReLU -> Softmax"
    print *, "Loss: Cross-Entropy"
    print *, "Optimizer: Gradient Descent"
    print *, "Weight Init: He initialization"
    print *, "Learning Rate:", learning_rate
    print *, "Max Epochs:", max_epochs
    print *, ""
    
    ! Initialize network
    call init_network_v2(net, layer_sizes, layer_activations, LOSS_CROSS_ENTROPY, 42)
    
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
            call forward_v2(net, X)
            
            ! Calculate loss
            loss = loss + calculate_loss(net, Y)
            
            ! Backward pass and update weights
            call backward_v2(net, Y, learning_rate)
        end do
        
        ! Average loss
        loss = loss / dble(num_samples)
        
        ! Print progress
        if (mod(epoch, 500) == 0 .or. epoch == 1) then
            print '(A,I6,A,F10.6)', "Epoch ", epoch, " | Loss: ", loss
        end if
        
        ! Early stopping
        if (loss < 1.0d-4) then
            print *, ""
            print *, "Early stopping: Loss < 1e-4"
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
    
    correct_predictions = 0
    
    ! Test the network
    do sample = 1, num_samples
        X(:, 1) = X_train(:, sample)
        Y(:, 1) = Y_train(:, sample)
        call forward_v2(net, X)
        
        output = get_output(net)
        
        ! Find predicted class (max probability)
        predicted_class = maxloc(output(:, 1), 1) - 1
        true_class = maxloc(Y_train(:, sample), 1) - 1
        
        if (predicted_class == true_class) then
            correct_predictions = correct_predictions + 1
        end if
        
        print '(A,I1,A,F5.2,A,F5.2,A,A,I1,A,F6.4,A,F6.4,A,F6.4,A)', &
            "Sample ", sample, " [", X(1,1), ",", X(2,1), "] | ", &
            "True: ", true_class, " | Pred: [", &
            output(1,1), ", ", output(2,1), ", ", output(3,1), "]"
        
        deallocate(output)
    end do
    
    accuracy = dble(correct_predictions) / dble(num_samples) * 100.0d0
    
    print *, ""
    print '(A,I1,A,I1)', "Correct: ", correct_predictions, " / ", num_samples
    print '(A,F6.2,A)', "Accuracy: ", accuracy, " %"
    print *, ""
    print *, "=========================================="
    
    ! Cleanup
    call destroy_network_v2(net)
    
end program phase2_demo
