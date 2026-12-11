#!/bin/bash


source /opt/AMD/aocc-compiler-6.0.0/setenv_AOCC.sh

cmake -B build -DCMAKE_CXX_COMPILER=aoc++

cmake --build build --target main-exe

./build/src/main-exe

plot/graph_trace_pro.py neural_net_data_0 --nn --weights --layer-gap 1.8 --node-gap 0.5 -o img/nn_with_data_0.png
plot/graph_trace_pro.py neural_net_data_1 --nn --weights --layer-gap 1.8 --node-gap 0.5 -o img/nn_with_data_1.png
plot/graph_trace_pro.py neural_net_data_2 --nn --weights --layer-gap 1.8 --node-gap 0.5 -o img/nn_with_data_2.png
plot/graph_trace_pro.py neural_net_data_3 --nn --weights --layer-gap 1.8 --node-gap 0.5 -o img/nn_with_data_3.png

plot/graph_trace_pro.py neural_net_loss_data_0 --nn --weights --layer-gap 1.8 --node-gap 0.5 -o img/nn_with_loss_data_0.png
plot/graph_trace_pro.py neural_net_loss_data_1 --nn --weights --layer-gap 1.8 --node-gap 0.5 -o img/nn_with_loss_data_1.png
plot/graph_trace_pro.py neural_net_loss_data_2 --nn --weights --layer-gap 1.8 --node-gap 0.5 -o img/nn_with_loss_data_2.png
plot/graph_trace_pro.py neural_net_loss_data_3 --nn --weights --layer-gap 1.8 --node-gap 0.5 -o img/nn_with_loss_data_3.png
