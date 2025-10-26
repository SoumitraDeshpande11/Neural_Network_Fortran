program phase3_4_demo
    use neural_network_v2
    use optimizer
    use metrics
    use model_io
    implicit none
    
    type(NeuralNetV2) :: net, loaded_net
    type(OptimizerState) :: opt
    real(8) :: X_train(2, 12), Y_train(4, 12)  ! 12 training samples, 4 classes
    real(8) :: X_test(2, 4), Y_test(4, 4)       ! 4 test samples
    real(8) :: X(2, 1), Y(4, 1)
    real(8) :: loss, learning_rate, momentum, l2_reg
    real(8), allocatable :: output(:,:), all_predictions(:,:)
    integer :: epoch, max_epochs, sample, num_train, num_test
    integer :: layer_sizes(4), layer_activations(3), layer_shapes(3, 2)
    real(8) :: dropout_rates(3)
    integer :: predicted_class, true_class, correct
    real(8) :: accuracy, precision, recall, f1
    integer :: class_idx
    
    ! ============================================
    ! 4-Class Classification Problem
    ! ============================================
    ! Class 0: Lower-left quadrant
    X_train(:, 1) = [-0.8d0, -0.8d0];  Y_train(:, 1) = [1.0d0, 0.0d0, 0.0d0, 0.0d0]
    X_train(:, 2) = [-0.6d0, -0.5d0];  Y_train(:, 2) = [1.0d0, 0.0d0, 0.0d0, 0.0d0]
    X_train(:, 3) = [-0.7d0, -0.6d0];  Y_train(:, 3) = [1.0d0, 0.0d0, 0.0d0, 0.0d0]
    
    ! Class 1: Upper-left quadrant
    X_train(:, 4) = [-0.8d0, 0.8d0];   Y_train(:, 4) = [0.0d0, 1.0d0, 0.0d0, 0.0d0]
    X_train(:, 5) = [-0.6d0, 0.7d0];   Y_train(:, 5) = [0.0d0, 1.0d0, 0.0d0, 0.0d0]
    X_train(:, 6) = [-0.5d0, 0.6d0];   Y_train(:, 6) = [0.0d0, 1.0d0, 0.0d0, 0.0d0]
    
    ! Class 2: Lower-right quadrant
    X_train(:, 7) = [0.8d0, -0.8d0];   Y_train(:, 7) = [0.0d0, 0.0d0, 1.0d0, 0.0d0]
    X_train(:, 8) = [0.7d0, -0.6d0];   Y_train(:, 8) = [0.0d0, 0.0d0, 1.0d0, 0.0d0]
    X_train(:, 9) = [0.6d0, -0.7d0];   Y_train(:, 9) = [0.0d0, 0.0d0, 1.0d0, 0.0d0]
    
    ! Class 3: Upper-right quadrant
    X_train(:, 10) = [0.8d0, 0.8d0];   Y_train(:, 10) = [0.0d0, 0.0d0, 0.0d0, 1.0d0]
    X_train(:, 11) = [0.7d0, 0.6d0];   Y_train(:, 11) = [0.0d0, 0.0d0, 0.0d0, 1.0d0]
    X_train(:, 12) = [0.6d0, 0.7d0];   Y_train(:, 12) = [0.0d0, 0.0d0, 0.0d0, 1.0d0]
    
    ! Test set (unseen data)
    X_test(:, 1) = [-0.75d0, -0.75d0]; Y_test(:, 1) = [1.0d0, 0.0d0, 0.0d0, 0.0d0]
    X_test(:, 2) = [-0.65d0, 0.75d0];  Y_test(:, 2) = [0.0d0, 1.0d0, 0.0d0, 0.0d0]
    X_test(:, 3) = [0.75d0, -0.75d0];  Y_test(:, 3) = [0.0d0, 0.0d0, 1.0d0, 0.0d0]
    X_test(:, 4) = [0.75d0, 0.75d0];   Y_test(:, 4) = [0.0d0, 0.0d0, 0.0d0, 1.0d0]
    
    num_train = 12
    num_test = 4
    
    ! ============================================
    ! Network Configuration
    ! ============================================
    layer_sizes = [2, 16, 8, 4]
    layer_activations(1) = ACT_RELU
    layer_activations(2) = ACT_RELU
    layer_activations(3) = ACT_SOFTMAX
    
    ! Dropout rates (0.0 = no dropout for output layer)
    dropout_rates = [0.2d0, 0.2d0, 0.0d0]
    
    ! ============================================
    ! Training Configuration
    ! ============================================
    learning_rate = 0.01d0
    momentum = 0.9d0
    l2_reg = 0.0001d0
    max_epochs = 3000
    
    print *, "=========================================="
    print *, "    Phase 3 & 4: Advanced Features       "
    print *, "=========================================="
    print *, ""
    print *, "Problem: 4-Class Quadrant Classification"
    print *, "Training samples:", num_train
    print *, "Test samples:", num_test
    print *, ""
    print *, "Network Architecture: 2 -> 16 -> 8 -> 4"
    print *, "Activations: ReLU -> ReLU -> Softmax"
    print *, "Loss: Cross-Entropy"
    print *, ""
    print *, "Phase 3 Features:"
    print *, "  - Momentum Optimizer (beta =", momentum, ")"
    print *, "  - L2 Regularization (lambda =", l2_reg, ")"
    print *, "  - Dropout Regularization (rates: 0.2, 0.2, 0.0)"
    print *, ""
    print *, "Phase 4 Features:"
    print *, "  - Save/Load Model"
    print *, "  - Performance Metrics (Accuracy, Precision, Recall, F1)"
    print *, ""
    print *, "Learning Rate:", learning_rate
    print *, "Max Epochs:", max_epochs
    print *, ""
    
    ! Initialize network with dropout
    call init_network_v2(net, layer_sizes, layer_activations, LOSS_CROSS_ENTROPY, 42, dropout_rates)
    
    ! Initialize optimizer
    layer_shapes(1, :) = [16, 2]
    layer_shapes(2, :) = [8, 16]
    layer_shapes(3, :) = [4, 8]
    call init_optimizer(opt, 3, layer_shapes, OPT_MOMENTUM, learning_rate, momentum, l2_reg)
    
    print *, "Training started..."
    print *, ""
    
    ! Training loop
    net%training_mode = .true.
    do epoch = 1, max_epochs
        loss = 0.0d0
        
        ! Train on each sample
        do sample = 1, num_train
            X(:, 1) = X_train(:, sample)
            Y(:, 1) = Y_train(:, sample)
            
            ! Forward pass
            call forward_v2(net, X)
            
            ! Calculate loss
            loss = loss + calculate_loss(net, Y)
            
            ! Backward pass (computes gradients)
            call backward_v2(net, Y, learning_rate)
            
            ! Update weights with optimizer
            call optimizer_step(opt, net%layers(1)%W, net%layers(1)%b, &
                              net%layers(1)%dW, net%layers(1)%db, 1, 16, 2)
            call optimizer_step(opt, net%layers(2)%W, net%layers(2)%b, &
                              net%layers(2)%dW, net%layers(2)%db, 2, 8, 16)
            call optimizer_step(opt, net%layers(3)%W, net%layers(3)%b, &
                              net%layers(3)%dW, net%layers(3)%db, 3, 4, 8)
        end do
        
        ! Average loss
        loss = loss / dble(num_train)
        
        ! Print progress
        if (mod(epoch, 300) == 0 .or. epoch == 1) then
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
    
    ! ============================================
    ! Save Model
    ! ============================================
    call save_model(net, "model_phase3_4.bin")
    print *, ""
    
    ! ============================================
    ! Evaluation on Test Set
    ! ============================================
    net%training_mode = .false.  ! Disable dropout for testing
    
    print *, "=========================================="
    print *, "Test Set Evaluation:"
    print *, "=========================================="
    print *, ""
    
    allocate(all_predictions(4, num_test))
    correct = 0
    
    do sample = 1, num_test
        X(:, 1) = X_test(:, sample)
        call forward_v2(net, X)
        output = get_output(net)
        all_predictions(:, sample) = output(:, 1)
        
        predicted_class = maxloc(output(:, 1), 1) - 1
        true_class = maxloc(Y_test(:, sample), 1) - 1
        
        if (predicted_class == true_class) correct = correct + 1
        
        print '(A,I1,A,F6.2,A,F6.2,A,A,I1,A,A,I1,A,F5.3,A,F5.3,A,F5.3,A,F5.3,A)', &
            "Test ", sample, " [", X_test(1,sample), ",", X_test(2,sample), "] | ", &
            "True: ", true_class, " | ", "Pred: ", predicted_class, " | [", &
            output(1,1), ", ", output(2,1), ", ", output(3,1), ", ", output(4,1), "]"
        
        deallocate(output)
    end do
    
    print *, ""
    print *, "=========================================="
    print *, "Performance Metrics:"
    print *, "=========================================="
    print *, ""
    
    ! Overall accuracy
    accuracy = calculate_accuracy(all_predictions, Y_test, num_test, 4)
    print '(A,F6.2,A)', "Overall Accuracy: ", accuracy, " %"
    print *, ""
    
    ! Per-class metrics
    do class_idx = 1, 4
        precision = calculate_precision(all_predictions, Y_test, num_test, 4, class_idx)
        recall = calculate_recall(all_predictions, Y_test, num_test, 4, class_idx)
        f1 = calculate_f1(precision, recall)
        
        print '(A,I1,A)', "Class ", class_idx-1, " Metrics:"
        print '(A,F6.4)', "  Precision: ", precision
        print '(A,F6.4)', "  Recall:    ", recall
        print '(A,F6.4)', "  F1-Score:  ", f1
        print *, ""
    end do
    
    deallocate(all_predictions)
    
    ! ============================================
    ! Load Model Demo
    ! ============================================
    print *, "=========================================="
    print *, "Testing Model Save/Load:"
    print *, "=========================================="
    print *, ""
    
    call load_model(loaded_net, "model_phase3_4.bin")
    loaded_net%training_mode = .false.
    
    print *, ""
    print *, "Testing loaded model on first test sample:"
    X(:, 1) = X_test(:, 1)
    call forward_v2(loaded_net, X)
    output = get_output(loaded_net)
    
    print '(A,F6.2,A,F6.2,A)', "Input: [", X_test(1,1), ", ", X_test(2,1), "]"
    print '(A,F5.3,A,F5.3,A,F5.3,A,F5.3,A)', "Output: [", &
        output(1,1), ", ", output(2,1), ", ", output(3,1), ", ", output(4,1), "]"
    print *, ""
    print *, "✓ Model successfully saved and loaded!"
    
    deallocate(output)
    
    print *, ""
    print *, "=========================================="
    print *, "All Phase 3 & 4 Features Demonstrated!"
    print *, "=========================================="
    
    ! Cleanup
    call destroy_network_v2(net)
    call destroy_network_v2(loaded_net)
    call destroy_optimizer(opt)
    
end program phase3_4_demo
