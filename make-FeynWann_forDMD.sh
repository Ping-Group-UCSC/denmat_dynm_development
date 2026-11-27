#!/bin/bash

module purge
module load openmpi/5.0.3-gcc-13.2.0 
module load cmake
module load gcc/13.2.0
module list

rm -r build-src_FeynWann_forDMD
mkdir build-src_FeynWann_forDMD && cd build-src_FeynWann_forDMD
export RPATHFLAG="-Wl,-rpath,/home/groups/ping_group/software/libs/mkl-2026.0/mkl/2026.0/mkl/2026.0/lib/intel64/"

export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/home/groups/ping_group/software/libs/mkl-2026.0/mkl/2026.0/mkl/2026.0/lib/intel64/

CC=mpicc CXX=mpicxx cmake \
 -D JDFTX_BUILD="/home/groups/ping_group/software/apps/jdftx-1.7.0/build" \
 -D JDFTX_SRC="/home/groups/ping_group/software/apps/jdftx-1.7.0/jdftx" \
 -D ForceFFTW=yes \
 -D FFTW3_PATH="/home/groups/ping_group/software/libs/fftw-3.3.10/build" \
 -D MKL_PATH="/home/groups/ping_group/software/libs/mkl-2026.0/mkl/2026.0" \
 -D EnableScaLAPACK=yes \
 -D GSL_PATH="/home/groups/ping_group/software/libs/gsl-2.7.1/build" \
 -D FFLAGS="-O3 -g -std=legacy" \
 -D LDFLAGS="${RPATHFLAG}" \
 -D EnablePETSc=yes \
 -D PETSC_PATH="/home/groups/ping_group/software/libs/petsc-3.19.4/build" \
../src_FeynWann_forDMD


make -j4
