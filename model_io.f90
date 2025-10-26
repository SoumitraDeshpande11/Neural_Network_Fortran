module model_io
    use neural_network_v2
    implicit none
    
contains
    
    ! Save model weights to file
    subroutine save_model(net, filename)
        type(NeuralNetV2), intent(in) :: net
        character(len=*), intent(in) :: filename
        integer :: unit, i, j, k, layer_idx
        
        open(newunit=unit, file=filename, form='unformatted', status='replace')
        
        ! Write header
        write(unit) net%num_layers
        write(unit) net%loss_type
        
        ! Write each layer
        do layer_idx = 1, net%num_layers
            write(unit) net%layers(layer_idx)%input_size
            write(unit) net%layers(layer_idx)%output_size
            write(unit) net%layers(layer_idx)%activation_type
            
            ! Write weights
            do i = 1, net%layers(layer_idx)%output_size
                do j = 1, net%layers(layer_idx)%input_size
                    write(unit) net%layers(layer_idx)%W(i, j)
                end do
            end do
            
            ! Write biases
            do i = 1, net%layers(layer_idx)%output_size
                write(unit) net%layers(layer_idx)%b(i, 1)
            end do
        end do
        
        close(unit)
        print *, "Model saved to: ", trim(filename)
    end subroutine save_model
    
    ! Load model weights from file
    subroutine load_model(net, filename)
        type(NeuralNetV2), intent(out) :: net
        character(len=*), intent(in) :: filename
        integer :: unit, i, j, layer_idx
        integer :: num_layers, loss_type, input_size, output_size, activation_type
        
        open(newunit=unit, file=filename, form='unformatted', status='old')
        
        ! Read header
        read(unit) num_layers
        read(unit) loss_type
        
        net%num_layers = num_layers
        net%loss_type = loss_type
        allocate(net%layers(num_layers))
        
        ! Read each layer
        do layer_idx = 1, num_layers
            read(unit) input_size
            read(unit) output_size
            read(unit) activation_type
            
            ! Allocate layer arrays
            net%layers(layer_idx)%input_size = input_size
            net%layers(layer_idx)%output_size = output_size
            net%layers(layer_idx)%activation_type = activation_type
            
            allocate(net%layers(layer_idx)%W(output_size, input_size))
            allocate(net%layers(layer_idx)%b(output_size, 1))
            allocate(net%layers(layer_idx)%z(output_size, 1))
            allocate(net%layers(layer_idx)%a(output_size, 1))
            allocate(net%layers(layer_idx)%dropout_mask(output_size, 1))
            allocate(net%layers(layer_idx)%dW(output_size, input_size))
            allocate(net%layers(layer_idx)%db(output_size, 1))
            
            ! Initialize dropout rate
            net%layers(layer_idx)%dropout_rate = 0.0d0
            net%layers(layer_idx)%dropout_mask = 1.0d0
            
            ! Read weights
            do i = 1, output_size
                do j = 1, input_size
                    read(unit) net%layers(layer_idx)%W(i, j)
                end do
            end do
            
            ! Read biases
            do i = 1, output_size
                read(unit) net%layers(layer_idx)%b(i, 1)
            end do
        end do
        
        ! Allocate input storage
        allocate(net%input(net%layers(1)%input_size, 1))
        
        close(unit)
        print *, "Model loaded from: ", trim(filename)
    end subroutine load_model
    
end module model_io
