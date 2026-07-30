all: slu_det.cu
slu_det.cu : dlu_det.cu
		cp dlu_det.cu slu_det.cu
		sed -i 's/double/float/g' slu_det.cu
		sed -i 's/Double/Float/g' slu_det.cu
		sed -i 's/dlu_/slu_/g' slu_det.cu
		sed -i 's/cublasZ/cublasC/g' slu_det.cu
		sed -i 's/cuCreal/cuCrealf/g' slu_det.cu
		sed -i 's/cuCimag/cuCimagf/g' slu_det.cu
		sed -i 's/cuCabs/cuCabsf/g' slu_det.cu
