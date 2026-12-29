#!/bin/sh
# Builds the plugin against LLVM 18.  Needs: llvm-18-dev, clang-18, g++.
set -e
LLVM_CONFIG=${LLVM_CONFIG:-llvm-config-18}
CXX=${CXX:-clang++-18}
$CXX -shared -fPIC -std=c++17 $($LLVM_CONFIG --cxxflags) \
     "$(dirname "$0")/PreciseRemarks.cpp" -o "$(dirname "$0")/PreciseRemarks.so"
echo "built compiler/PreciseRemarks.so"
