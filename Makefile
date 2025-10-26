# Makefile for Neural Network in Fortran
FC = gfortran
FFLAGS = -O2 -Wall

# Targets
TARGET_PHASE1 = neural_net
TARGET_PHASE2 = neural_net_phase2
TARGET_PHASE3_4 = neural_net_phase3_4

# Core modules
CORE_MODULES = matrix_ops.o activations.o
PHASE1_MODULES = $(CORE_MODULES) neural_network.o
PHASE2_MODULES = $(CORE_MODULES) neural_network_v2.o
PHASE3_4_MODULES = $(CORE_MODULES) neural_network_v2.o optimizer.o metrics.o model_io.o

all: $(TARGET_PHASE1) $(TARGET_PHASE2) $(TARGET_PHASE3_4)

# Phase 1 target (XOR with 2-layer network)
$(TARGET_PHASE1): $(PHASE1_MODULES) main.o
	$(FC) $(FFLAGS) -o $(TARGET_PHASE1) $(PHASE1_MODULES) main.o

# Phase 2 target (Multi-class with multi-layer network)
$(TARGET_PHASE2): $(PHASE2_MODULES) main_phase2.o
	$(FC) $(FFLAGS) -o $(TARGET_PHASE2) $(PHASE2_MODULES) main_phase2.o

# Phase 3 & 4 target (Advanced features)
$(TARGET_PHASE3_4): $(PHASE3_4_MODULES) main_phase3_4.o
	$(FC) $(FFLAGS) -o $(TARGET_PHASE3_4) $(PHASE3_4_MODULES) main_phase3_4.o

# Module dependencies
matrix_ops.o: matrix_ops.f90
	$(FC) $(FFLAGS) -c matrix_ops.f90

activations.o: activations.f90
	$(FC) $(FFLAGS) -c activations.f90

neural_network.o: neural_network.f90 matrix_ops.o activations.o
	$(FC) $(FFLAGS) -c neural_network.f90

neural_network_v2.o: neural_network_v2.f90 matrix_ops.o activations.o
	$(FC) $(FFLAGS) -c neural_network_v2.f90

optimizer.o: optimizer.f90
	$(FC) $(FFLAGS) -c optimizer.f90

metrics.o: metrics.f90
	$(FC) $(FFLAGS) -c metrics.f90

model_io.o: model_io.f90 neural_network_v2.o
	$(FC) $(FFLAGS) -c model_io.f90

main.o: main.f90 neural_network.o
	$(FC) $(FFLAGS) -c main.f90

main_phase2.o: main_phase2.f90 neural_network_v2.o
	$(FC) $(FFLAGS) -c main_phase2.f90

main_phase3_4.o: main_phase3_4.f90 neural_network_v2.o optimizer.o metrics.o model_io.o
	$(FC) $(FFLAGS) -c main_phase3_4.f90

clean:
	rm -f *.o *.mod $(TARGET_PHASE1) $(TARGET_PHASE2) $(TARGET_PHASE3_4) *.bin

# Run Phase 1
run: $(TARGET_PHASE1)
	./$(TARGET_PHASE1)

# Run Phase 2
run2: $(TARGET_PHASE2)
	./$(TARGET_PHASE2)

# Run Phase 3 & 4
run3: $(TARGET_PHASE3_4)
	./$(TARGET_PHASE3_4)

.PHONY: all clean run run2 run3
