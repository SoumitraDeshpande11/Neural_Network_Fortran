module metrics
    implicit none
    
contains
    
    ! Calculate accuracy for classification
    function calculate_accuracy(predictions, targets, n_samples, n_classes) result(accuracy)
        integer, intent(in) :: n_samples, n_classes
        real(8), intent(in) :: predictions(n_classes, n_samples)
        real(8), intent(in) :: targets(n_classes, n_samples)
        real(8) :: accuracy
        integer :: i, pred_class, true_class, correct
        
        correct = 0
        do i = 1, n_samples
            pred_class = maxloc(predictions(:, i), 1)
            true_class = maxloc(targets(:, i), 1)
            if (pred_class == true_class) then
                correct = correct + 1
            end if
        end do
        
        accuracy = dble(correct) / dble(n_samples) * 100.0d0
    end function calculate_accuracy
    
    ! Calculate precision for a specific class
    function calculate_precision(predictions, targets, n_samples, n_classes, class_idx) result(precision)
        integer, intent(in) :: n_samples, n_classes, class_idx
        real(8), intent(in) :: predictions(n_classes, n_samples)
        real(8), intent(in) :: targets(n_classes, n_samples)
        real(8) :: precision
        integer :: i, pred_class, true_class, true_positive, false_positive
        
        true_positive = 0
        false_positive = 0
        
        do i = 1, n_samples
            pred_class = maxloc(predictions(:, i), 1)
            true_class = maxloc(targets(:, i), 1)
            
            if (pred_class == class_idx) then
                if (true_class == class_idx) then
                    true_positive = true_positive + 1
                else
                    false_positive = false_positive + 1
                end if
            end if
        end do
        
        if (true_positive + false_positive > 0) then
            precision = dble(true_positive) / dble(true_positive + false_positive)
        else
            precision = 0.0d0
        end if
    end function calculate_precision
    
    ! Calculate recall for a specific class
    function calculate_recall(predictions, targets, n_samples, n_classes, class_idx) result(recall)
        integer, intent(in) :: n_samples, n_classes, class_idx
        real(8), intent(in) :: predictions(n_classes, n_samples)
        real(8), intent(in) :: targets(n_classes, n_samples)
        real(8) :: recall
        integer :: i, pred_class, true_class, true_positive, false_negative
        
        true_positive = 0
        false_negative = 0
        
        do i = 1, n_samples
            pred_class = maxloc(predictions(:, i), 1)
            true_class = maxloc(targets(:, i), 1)
            
            if (true_class == class_idx) then
                if (pred_class == class_idx) then
                    true_positive = true_positive + 1
                else
                    false_negative = false_negative + 1
                end if
            end if
        end do
        
        if (true_positive + false_negative > 0) then
            recall = dble(true_positive) / dble(true_positive + false_negative)
        else
            recall = 0.0d0
        end if
    end function calculate_recall
    
    ! Calculate F1 score
    function calculate_f1(precision, recall) result(f1)
        real(8), intent(in) :: precision, recall
        real(8) :: f1
        
        if (precision + recall > 0.0d0) then
            f1 = 2.0d0 * precision * recall / (precision + recall)
        else
            f1 = 0.0d0
        end if
    end function calculate_f1
    
end module metrics
