#!/bin/bash


source /opt/AMD/aocc-compiler-6.0.0/setenv_AOCC.sh

cmake -B build -DCMAKE_CXX_COMPILER=aoc++

cmake --build build --target main-exe

./build/src/main-exe
./plot/graph_trace.py