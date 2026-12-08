# Super Time Stepping(STS) and extended STS Methods for gkeyll

The purpose of this branch is to provide the full set of test codes for gkeyll testing.  The following instructions should guide you through the steps required to compile, run, and postprocess those tests.

This is a repository of [SUNDIALS](https://github.com/LLNL/sundials)-based applications to assess and demonstrate the parallel performance of new super-time-stepping (STS) method capabilities that have been added to SUNDIALS as part of the [CEDA SciDAC project](https://sites.google.com/pppl.gov/ceda-scidac-5?usp=sharing).


## Installation

The following steps describe how to build the demonstration code in a Linux or OS X environment.


### Getting the Code

To obtain the code, clone this repository with Git:

```bash
git clone https://github.com/sundials-codes/ceda-demonstrations.git
```


### Requirements

To compile the codes in this repository you will need:

* [CMake](https://cmake.org) 3.20 or newer (both for SUNDIALS and for this repository)

* C compiler (C99 standard), C++ compiler (C++11 standard), and Fortran compiler (for building the dependencies below)

* an MPI library e.g., [OpenMPI](https://www.open-mpi.org/), [MPICH](https://www.mpich.org/), etc. (OpenMPI is installed in the steps below)


The codes in this repository depend on two external libraries:

* [SUNDIALS](https://github.com/LLNL/sundials)

* [Gkeyll](https://github.com/gkeyllorg/gkeyll.git)

If these are not already available on your system, they may be cloned from GitHub as submodules.  After cloning this repository using the command above, you can retrieve these submodules via:

```bash
cd ceda-demonstrations/deps
git submodule init
git submodule update
```

We note that a particular benefit of retrieving these dependencies using the submodules is that these point to specific revisions of both libraries that are known to work correctly with the codes in this repository.

### Building the Dependencies

We recommend that users follow the posted instructions for installing both SUNDIALS and Gkeyll. Gkeyll's dependencies must be installed first, followed by SUNDIALS and then Gkeyll with SUNDIALS support enabled.

> Note: Deactivate any environments (e.g., Spack or environment modules) that may conflict with the installations below before installing.

#### Gkeyll Dependencies

[The Gkeyll build instructions are linked here](https://gkeyll.readthedocs.io/en/latest/install.html).  Note that these instructions are for Gkeyll as a whole, only a subset of these instructions pertain to Gkeyll.

The remainder of this section assumes that Gkeyll has not been built on this machine before, and summarizes the minimal steps to install Gkeyll and its dependencies into the `deps/gkylsoft` folder.  These closely follow the Gkeyll documentation steps for ["Installing from source manually"](https://gkeyll.readthedocs.io/en/latest/install.html#installing-from-source-manually), and so we omit explanation except where necessary.

We assume that this repository will be built using the `gcc`, `g++` and `gfortran` compilers, and that these are already in the user's current `$PATH`. Environment management tools such as Spack or environment modules should be deactivated to avoid conflicts with the build process.

To install Gkeyll's dependencies, from the top-level folder for this repository,

```bash
export GKYLSOFT=$PWD/deps/gkylsoft
export SUNDIALS_INSTALL=$PWD/deps/sundials-install
cd deps/gkeyll/install-deps
./mkdeps.sh CC=gcc CXX=g++ FC=gfortran \ 
    --prefix="$GKYLSOFT" \ 
    --build-superlu=yes \
    --build-openmpi=yes \
    --build-openblas=yes
```

*Note: the `mkdeps.sh` command may fail with some more recent versions of CMake.  If that occurs, edit line 32 in `deps/gkeyll/install-deps/build-superlu.sh` to:*

```bash
cmake -DCMAKE_C_FLAGS="-g -O3 -fPIC" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=$PREFIX \
      -DCMAKE_INSTALL_LIBDIR=lib \
      -Denable_tests=NO \
      -Denable_internal_blaslib=NO \
      -DXSDK_ENABLE_Fortran=NO \
      -DCMAKE_POLICY_VERSION_MINIMUM=3.5 ..
```

*Note: we've experienced OpenBLAS build failures on some Linux systems when using the `mkdeps.sh` command above.  If that occurs, you can omit that from the dependency build,

```bash
cd deps/gkeyll/install-deps
./mkdeps.sh CC=gcc CXX=g++ FC=gfortran \
    --prefix="$GKYLSOFT" \
    --build-superlu=yes \
    --build-openmpi=yes
```

you should install OpenBLAS and LAPACK separately on your system (e.g., using `apt-get` or `yum`), and ensure that SuperLU uses the system BLAS installation if required. In the subsequent Gkeyll `configure` line you should manually specify the corresponding include and library locations, as described below.

#### SUNDIALS

[The SUNDIALS build instructions are linked here](https://sundials.readthedocs.io/en/latest/sundials/Install_link.html#building-and-installing-with-cmake).  Note that of the many SUNDIALS build options, this repository requires only a minimal SUNDIALS build with (**required**) MPI.

The following steps can be used to build SUNDIALS using a minimal configuration that leverages the dependencies that were already installed in the previous step. In particular, we use the same compiler toolchain and OpenMPI installation for SUNDIALS and Gkeyll.

```bash
cd deps/sundials
export FC=gfortran
export MPI_ROOT=$GKYLSOFT/openmpi-4.1.6
export PATH="$MPI_ROOT/bin:$PATH"
mkdir build
cd build
cmake -DCMAKE_INSTALL_PREFIX="$SUNDIALS_INSTALL" -DCMAKE_INSTALL_LIBDIR=lib \
      -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ \
      -DCMAKE_Fortran_COMPILER=gfortran \
      -DSUNDIALS_ENABLE_MPI=ON -DSUNDIALS_INDEX_SIZE=32 \
      -DSUNDIALS_ENABLE_LAPACK=ON \
      -DMPI_C_COMPILER="$MPI_ROOT/bin/mpicc" \
      -DMPIEXEC_EXECUTABLE="$MPI_ROOT/bin/mpiexec" ..
make -j install
```

*Note: adjust `MPI_ROOT` if the dependency installer installs a different version of OpenMPI. If rebuilding SUNDIALS with a different MPI installation, use a fresh CMake build directory.*

#### Gkeyll

Gkeyll uses a Makefile-based build system, that relies on "machine files" for configuration.  For systems where existing machine files can be used, we recommend that users follow the "Gkeyll build instructions" linked above.  We recommend that the same MPI library is used when building SUNDIALS, Gkeyll's dependencies, Gkeyll, and this repository, so it may be necessary to rebuild SUNDIALS above using the same MPI compiler wrappers as are used in the Gkeyll machine files.

To install Gkeyll with SUNDIALS support enabled, from the top-level folder for this repository (using the same shell as above),

```bash
cd deps/gkeyll
./configure CC=gcc --prefix="$GKYLSOFT" \
    --use-mpi=yes \
    --mpi-inc="$MPI_ROOT/include" \
    --mpi-lib="$MPI_ROOT/lib" \
    --use-sundials=yes \
    --sundials-inc="$SUNDIALS_INSTALL/include" \
    --sundials-lib="$SUNDIALS_INSTALL/lib"
make -j install
```

The `--use-sundials=yes` option enables the `GKYL_HAVE_SUNDIALS` preprocessor definition. If Gkeyll was previously built without SUNDIALS support, run `make clean` before rebuilding. If the MPI libraries were installed into `lib64` instead of `lib`, adjust `--mpi-lib` accordingly.

If OpenBLAS was installed separately as described above, replace the `configure` command with, e.g.,

```bash
./configure CC=gcc --prefix="$GKYLSOFT" \
    --use-mpi=yes \
    --mpi-inc="$MPI_ROOT/include" \
    --mpi-lib="$MPI_ROOT/lib" \
    --use-sundials=yes \
    --sundials-inc="$SUNDIALS_INSTALL/include" \
    --sundials-lib="$SUNDIALS_INSTALL/lib" \
    --lapack-lib=/usr/lib/x86_64-linux-gnu/ \
    --lapack-lib-name=lapacke \
    --lapack-inc=/usr/include/
```

Adjust the LAPACK library name and include and library paths as needed for your system.

#### `gk_lbo_relax_nonuniv` tests ####

To build the `gk_lbo_relax_nonuniv` tests, you need to navigate to the appropriate directory and follow the instructions below:

```bash
cd gk_lbo_relax_nonuniv
cp $GKYLSOFT/gkeyll/share/Makefile .
make
```

After building the executables using the above instructions, the full set of `gk_lbo_relax_nonuniv` tests may be run using the commands from the top-level repository directory:

```bash
cd gk_lbo_relax_nonuniv
./gk_lbo_relax_nonuniv
```
