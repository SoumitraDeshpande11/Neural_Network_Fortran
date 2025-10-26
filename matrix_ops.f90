module matrix_ops
    implicit none
    
contains
    
    ! Matrix multiplication: C = A * B
    subroutine matmul_2d(A, B, C, m, n, p)
        integer, intent(in) :: m, n, p
        real(8), intent(in) :: A(m, n), B(n, p)
        real(8), intent(out) :: C(m, p)
        integer :: i, j, k
        
        C = 0.0d0
        do i = 1, m
            do j = 1, p
                do k = 1, n
                    C(i, j) = C(i, j) + A(i, k) * B(k, j)
                end do
            end do
        end do
    end subroutine matmul_2d
    
    ! Matrix transpose: B = A^T
    subroutine transpose_2d(A, B, m, n)
        integer, intent(in) :: m, n
        real(8), intent(in) :: A(m, n)
        real(8), intent(out) :: B(n, m)
        integer :: i, j
        
        do i = 1, m
            do j = 1, n
                B(j, i) = A(i, j)
            end do
        end do
    end subroutine transpose_2d
    
    ! Element-wise multiplication: C = A .* B
    subroutine elementwise_mult(A, B, C, m, n)
        integer, intent(in) :: m, n
        real(8), intent(in) :: A(m, n), B(m, n)
        real(8), intent(out) :: C(m, n)
        integer :: i, j
        
        do i = 1, m
            do j = 1, n
                C(i, j) = A(i, j) * B(i, j)
            end do
        end do
    end subroutine elementwise_mult
    
    ! Add scalar to matrix: B = A + scalar
    subroutine add_scalar(A, scalar, B, m, n)
        integer, intent(in) :: m, n
        real(8), intent(in) :: A(m, n), scalar
        real(8), intent(out) :: B(m, n)
        integer :: i, j
        
        do i = 1, m
            do j = 1, n
                B(i, j) = A(i, j) + scalar
            end do
        end do
    end subroutine add_scalar
    
    ! Matrix addition: C = A + B
    subroutine matrix_add(A, B, C, m, n)
        integer, intent(in) :: m, n
        real(8), intent(in) :: A(m, n), B(m, n)
        real(8), intent(out) :: C(m, n)
        integer :: i, j
        
        do i = 1, m
            do j = 1, n
                C(i, j) = A(i, j) + B(i, j)
            end do
        end do
    end subroutine matrix_add
    
    ! Matrix subtraction: C = A - B
    subroutine matrix_sub(A, B, C, m, n)
        integer, intent(in) :: m, n
        real(8), intent(in) :: A(m, n), B(m, n)
        real(8), intent(out) :: C(m, n)
        integer :: i, j
        
        do i = 1, m
            do j = 1, n
                C(i, j) = A(i, j) - B(i, j)
            end do
        end do
    end subroutine matrix_sub
    
    ! Initialize random weights (small values)
    subroutine random_weights(W, m, n, seed)
        integer, intent(in) :: m, n, seed
        real(8), intent(out) :: W(m, n)
        integer :: i, j
        real(8) :: r
        
        call srand(seed)
        do i = 1, m
            do j = 1, n
                call random_number(r)
                W(i, j) = (r - 0.5d0) * 2.0d0  ! Range: -1 to 1
            end do
        end do
    end subroutine random_weights
    
end module matrix_ops
