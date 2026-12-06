#################################################################
#  Makefile for Monte Carlo eXtreme - OpenCL (MCXCL)
#  Qianqian Fang <q.fang at neu.edu>
#  2009/04/02
#
#  Build targets:
#    make           - OpenCL binary (default)
#    make mex       - MATLAB mex (OpenCL)
#    make oct       - Octave mex (OpenCL)
#################################################################

#CXX=g++
AR=$(CXX)       # the C++ compiler links (g++-12 on macOS: jdai needs its libstdc++)
IOCC=ioc64
MEX=mex
DOXY=doxygen

BINARY=mcxcl
OUTPUT_DIR=../bin
DOCDIR=../doc
INCLUDEDIRS=

CCOPT=-g -pedantic -Wall -Wno-overlength-strings -O3 -DUSE_OS_TIMER
CPPOPT:=$(CCOPT) -Wno-variadic-macros
CCOPT+=-std=c99

ifdef DEBUG
    CUCCOPT += -DMCX_GPU_DEBUG
endif

DLLFLAG=-fPIC
OMP=#-fopenmp
OUTPUTFLAG:=-o
XXD=xxd

# jdai (jdai/jdai.hpp: JSON, BJData, JData) deflates and inflates zlib/gzip on several threads
USERLINKOPT?=-pthread
DOXYCFG=mcx_doxygen.cfg

#################################################################
# Source file lists
#################################################################

# Common files
FILES_COMMON=mcx_utils mcx_lang mcx_tictoc mcxcl mcx_shapes mcx_neurojson mcx_mie mcx_jdata jdai/jdai_impl

# OpenCL-specific host code
FILES_OCL=mcx_host

# The OpenCL kernel to be embedded
CLPROGRAM=mcx_core

#################################################################
# Backend selection via make targets
#################################################################

USERCCFLAGS ?=
# the output is accumulated as exact 64-bit fixed-point integers, whose sums do not depend on the
# order of the additions; "make floatsum" builds the float sums of the releases before v2026
ACCUMOPT ?= -DUSE_FIXEDPOINT
FILES = $(FILES_COMMON)
CLSOURCE =

# --- OpenCL backend (default, and when no goal specified) ---
ifneq (,$(filter $(MAKECMDGOALS),all static mex oct intelcpu unittest fixed floatsum))
    USERCCFLAGS += -DUSE_OPENCL -DMCX_OPENCL -DMCX_EMBED_CL
    FILES += $(FILES_OCL)
    CLSOURCE = $(addsuffix $(CLHEADER), $(CLPROGRAM))
endif

ifeq ($(MAKECMDGOALS),)
    USERCCFLAGS += -DUSE_OPENCL -DMCX_OPENCL -DMCX_EMBED_CL
    FILES += $(FILES_OCL)
    CLSOURCE = $(addsuffix $(CLHEADER), $(CLPROGRAM))
endif

# after the += above: override (which also keeps it when USERCCFLAGS is given on the command
# line) makes make ignore any later plain assignment to USERCCFLAGS
override USERCCFLAGS += $(ACCUMOPT)

#################################################################
# Platform detection and library paths
#################################################################

ARCH = $(shell uname -m)
PLATFORM = $(shell uname -s)

# setup for amd
AMDAPPSDKROOT ?=/opt/AMDAPPSDK-3.0
HAS_AMD := $(shell [ -d $(AMDAPPSDKROOT) ] && echo "1" )
ifeq ($(HAS_AMD), 1)
  LIBOPENCLDIR=$(AMDAPPSDKROOT)/lib/x86_64
  INCLUDEDIRS +=-I$(AMDAPPSDKROOT)/include
endif

LIBOPENCLDIR ?= /usr/lib/x86_64-linux-gnu

LIBOPENCL?=-lOpenCL

OBJSUFFIX=.o
EXESUFFIX=
CLHEADER=.clh

MAKE       ?= make
ECHO       := echo
MKDIR      := mkdir

MEXLINKLIBS=-L"\$$MATLABROOT/extern/lib/\$$ARCH" -L"\$$MATLABROOT/bin/\$$ARCH" -lmx -lmex

#################################################################
# Platform-specific overrides
#################################################################

ifeq ($(findstring CYGWIN,$(PLATFORM)), CYGWIN)
  EXTRALIB   +=-static
  LINKOPT=-L$(LIBOPENCLDIR) $(LIBOPENCL) $(EXTRALIB)
  INCLUDEDIRS +=-I"./mingw64/include"
  CPPOPT =-D_CRT_SECURE_NO_DEPRECATE -DWIN32
  CCOPT +=-D__USE_MINGW_ANSI_STDIO=1
  OBJSUFFIX=.o
  EXESUFFIX=.exe
  LIBOPENCL   ="c:\Windows\System32\OpenCL.dll"
  MEXCCOPT+=-DMX_COMPAT_32
  MEX        :=cmd /c mex.bat -v -f mexopts_msys2_gcc.xml
  DLLFLAG=
  MEXLINKLIBS="\$$LINKLIBS"
else ifeq ($(findstring MINGW64,$(PLATFORM)), MINGW64)
  MW_MINGW64_LOC?=/c/msys64/usr
  MEX        :=cmd //c mex.bat -f mexopts_msys2_gcc.xml
  CCOPT +=-D__USE_MINGW_ANSI_STDIO=1
  INCLUDEDIRS+=-I"./mingw64/include"
  LIBOPENCL   ="c:\Windows\System32\OpenCL.dll"
  EXTRALIB   +=-static
  LINKOPT=-L$(LIBOPENCLDIR) $(LIBOPENCL) $(EXTRALIB)
  MEXCCOPT+=-DMX_COMPAT_32
  DLLFLAG    =
  MEXLINKLIBS="\$$LINKLIBS"
else ifeq ($(findstring MSYS,$(PLATFORM)), MSYS)
  MEX        :=cmd //c mex.bat -f mexopts_msys2_gcc.xml
  CCOPT +=-D__USE_MINGW_ANSI_STDIO=1
  INCLUDEDIRS+=-I"./mingw64/include"
  LIBOPENCL   ="c:\Windows\System32\OpenCL.dll"
  EXTRALIB   +=-static
  LINKOPT=-L$(LIBOPENCLDIR) $(LIBOPENCL) $(EXTRALIB)
  MEXCCOPT+=-DMX_COMPAT_32
  DLLFLAG    =
  MEXLINKLIBS="\$$LINKLIBS"
else ifeq ($(findstring Darwin,$(PLATFORM)), Darwin)
  INCLUDEDIRS+=-I/System/Library/Frameworks/OpenCL.framework/Headers
  LIBOPENCL=-framework OpenCL
  LIBOPENCLDIR=/System/Library/Frameworks/OpenCL.framework/Versions/A
  AR+=-g -L$(LIBOPENCLDIR) $(LIBOPENCL)
else
  LINKOPT=-g -L$(LIBOPENCLDIR) $(LIBOPENCL)
endif

ifeq ($(findstring x86_64,$(ARCH)), x86_64)
  CCOPT  +=-m64
  CPPOPT +=-m64
endif

#################################################################
# Mex/Oct file list overrides
#################################################################

ifneq (,$(filter $(MAKECMDGOALS),mex oct))
  CCOPT+=-fPIC
  # mcxlab uses jdai's JSON reader only (shapes, translations): the linker drops the rest
  CCOPT+=-ffunction-sections -fdata-sections
  CPPOPT+=-ffunction-sections -fdata-sections
  # Octave exports every visible symbol of a .mex, which would keep all of jdai; mexFunction
  # (mcxlabcl.cpp, compiled by mex/mkoctfile) stays visible
  HIDEOPT=-fvisibility=hidden -DJDAI_API= -DLZ4LIB_VISIBILITY=
  ifeq ($(findstring Darwin,$(PLATFORM)), Darwin)
    GCLINKOPT=-Wl,-dead_strip
  else
    GCLINKOPT=-Wl,--gc-sections
  endif
endif

ifeq ($(MAKECMDGOALS),mex)
  FILES=mcx_host mcx_utils mcx_lang mcx_tictoc mcx_shapes mcx_mie mcx_jdata jdai/jdai_impl
  USERLINKOPT=
endif

ifeq ($(MAKECMDGOALS),oct)
  FILES=mcx_host mcx_utils mcx_lang mcx_tictoc mcx_shapes mcx_mie mcx_jdata jdai/jdai_impl
  USERLINKOPT=
endif

ifeq ($(MAKECMDGOALS),static)
  LINKOPT:=-static-libgcc -static-libstdc++ $(LINKOPT) -Wl,-Bstatic -lm
endif

#################################################################
# Mex/Oct compiler and flag overrides
#################################################################

mex:        AR=$(MEX)
mex:        LINKOPT=CXXFLAGS='$$CXXFLAGS -g -DMCX_CONTAINER -DMATLAB_MEX_FILE $(CPPOPT) $(MEXCCOPT) $(USERCCFLAGS)' LINKLIBS="$(MEXLINKLIBS) $(MEXLINKOPT) $(GCLINKOPT)" COMPFLAGS='' DEFINES='' CXXLIBS='$$CXXLIBS $(MEXLINKOPT) -L$(LIBOPENCLDIR) $(LIBOPENCL)'
mex oct:    OUTPUT_DIR=../mcxlabcl
mex:        OUTPUTFLAG:=-output
mex:        BINARY=mcxcl
mex oct:    CCOPT+=$(DLLFLAG) -DMCX_CONTAINER -DMATLAB_MEX_FILE
mex oct:    CPPOPT+=$(DLLFLAG) -DMCX_CONTAINER -DMATLAB_MEX_FILE
mex:        LINKOPT+=mcxlabcl.cpp -outdir $(OUTPUT_DIR) $(INCLUDEDIRS)

OCT_LDFLAGS := $(shell mkoctfile -p LDFLAGS 2>/dev/null)

oct:        BINARY=mcxcl.mex
oct:        AR=XTRA_CFLAGS=' ' XTRA_CXXFLAGS=' ' CXXFLAGS='-std=c++11 $(CPPOPT) $(MEXCCOPT) $(USERCCFLAGS)' LDFLAGS='$(OCT_LDFLAGS) -g -L$(LIBOPENCLDIR) $(LIBOPENCL)' mkoctfile -v
oct:        LINKOPT=--mex -DMATLAB_MEX_FILE mcxlabcl.cpp $(INCLUDEDIRS) $(MEXLINKOPT) $(GCLINKOPT)

#################################################################
# Object lists
#################################################################

OBJS      := $(addsuffix $(OBJSUFFIX), $(FILES))
# CLSOURCE is set conditionally in the backend selection block above

#################################################################
# Build targets
#################################################################

floatsum:   ACCUMOPT=

all mex oct intelcpu static fixed floatsum: $(OUTPUT_DIR)/$(BINARY)

makedirs:
	@if test ! -d $(OUTPUT_DIR); then $(MKDIR) -p $(OUTPUT_DIR); fi
makedocdir:
	@if test ! -d $(DOCDIR); then $(MKDIR) -p $(DOCDIR); fi

#################################################################
# Embed OpenCL kernel via xxd
#
# mcx_core.cl is converted to a .clh header via xxd for embedding.
#################################################################

$(CLPROGRAM)$(CLHEADER): $(CLPROGRAM).cl
	@$(ECHO) "Generating embedded OpenCL kernel header..."
	$(XXD) -i $(CLPROGRAM).cl | sed 's/\([0-9a-f]\)$$/&, 0x00/' > $(CLPROGRAM)$(CLHEADER)

#################################################################
# Compile rules
#################################################################

## mcx_utils.c embeds the OpenCL kernel; recompile whenever mcx_core.cl changes ##
mcx_utils$(OBJSUFFIX) mcx_host$(OBJSUFFIX): $(CLSOURCE)
## mcx_utils.c embeds the built-in benchmarks ##
mcx_utils$(OBJSUFFIX): mcx_bench.h
## the JSON/JData units use the jdai header; jdai_impl compiles its implementation once ##
mcx_jdata$(OBJSUFFIX) mcx_shapes$(OBJSUFFIX): mcx_jdata.hpp jdai/jdai.hpp
jdai/jdai_impl$(OBJSUFFIX): jdai/jdai.hpp

## their compiler: JDAICXX=clang++ for a macOS MATLAB mex, which links with clang++ and libc++ ##
JDAICXX?=$(CXX)
mcx_jdata$(OBJSUFFIX) mcx_shapes$(OBJSUFFIX) jdai/jdai_impl$(OBJSUFFIX): %$(OBJSUFFIX): %.cpp
	$(JDAICXX) $(INCLUDEDIRS) $(CPPOPT) -std=c++11 $(HIDEOPT) $(USERCCFLAGS) -c -o $@ $<

##  Compile .c files  ##
%$(OBJSUFFIX): %.c
	$(CC) $(INCLUDEDIRS) $(CCOPT) $(HIDEOPT) $(USERCCFLAGS) -c -o $@ $<

##  Compile .cpp files (for g++ compiled files)  ##
%$(OBJSUFFIX): %.cpp
	$(CXX) $(INCLUDEDIRS) $(CPPOPT) $(HIDEOPT) $(USERCCFLAGS) -c -o $@ $<

#################################################################
# Link
#################################################################

$(OUTPUT_DIR)/$(BINARY): makedirs $(CLSOURCE) $(OBJS)
	@$(ECHO) "Linking $@ ..."
	$(AR) $(OBJS) $(LINKOPT) $(OUTPUTFLAG) $(OUTPUT_DIR)/$(BINARY) $(USERLINKOPT)

##  Host unit tests (test/unit), linked with the same objects as mcxcl except its main() ##
# the EXPECT_EXIT cases run OpenCL in a fork()ed child, which macOS kills unless
# its Objective-C runtime (under the OpenCL framework) allows that; ignored elsewhere
unittest: makedirs $(CLSOURCE) $(OBJS)
	$(CC) $(INCLUDEDIRS) $(CCOPT) $(USERCCFLAGS) -I. -c -o test_utils$(OBJSUFFIX) ../test/unit/test_utils.c
	$(CC) $(INCLUDEDIRS) $(CCOPT) $(USERCCFLAGS) -I. -c -o test_main$(OBJSUFFIX) ../test/unit/test_main.c
	$(AR) test_main$(OBJSUFFIX) test_utils$(OBJSUFFIX) $(filter-out mcxcl$(OBJSUFFIX),$(OBJS)) $(LINKOPT) $(OUTPUTFLAG) $(OUTPUT_DIR)/mcxcl_unittest$(EXESUFFIX) $(USERLINKOPT)
	OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES $(OUTPUT_DIR)/mcxcl_unittest$(EXESUFFIX)

#################################################################
# Utilities
#################################################################

intelcpu:
	$(IOCC) -cmd=build -input=mcx_core.cl -device=cpu -spir64=mcx_core_intelcpu.bc -bo="-cl-std=CL1.2"

##  Documentation  ##
doc: makedocdir
	$(DOXY) $(DOXYCFG)

clean:
	-rm -f $(OBJS) $(addsuffix $(OBJSUFFIX), $(FILES_OCL)) $(CLPROGRAM)$(CLHEADER)
	-rm -f $(OUTPUT_DIR)/$(BINARY)$(EXESUFFIX)
	-rm -f $(OUTPUT_DIR)/mcxcl$(EXESUFFIX)
	-rm -f test_utils$(OBJSUFFIX) test_main$(OBJSUFFIX) $(OUTPUT_DIR)/mcxcl_unittest$(EXESUFFIX)

xxd:
	@if [ -z `which ${XXD}` ]; then \
	    echo "Please first install 'xxd' utility."; exit 1;\
	fi

pretty:
	astyle \
	    --style=attach \
	    --indent=spaces=4 \
	    --indent-modifiers \
	    --indent-switches \
	    --indent-preproc-block \
	    --indent-preproc-define \
	    --indent-col1-comments \
	    --pad-oper \
	    --pad-header \
	    --align-pointer=type \
	    --align-reference=type \
	    --add-brackets \
	    --convert-tabs \
	    --close-templates \
	    --lineend=linux \
	    --preserve-date \
	    --suffix=none \
	    --formatted \
	    --break-blocks \
	    --exclude=mcx_bench.h \
	   "*.c" "*.h" "*.cpp" "*.cl"

.PHONY: all clean doc makedirs makedocdir xxd pretty \
        static intelcpu mex oct
