# BBGrade

**BBGrade** is a small autograd engine implemented in C++ for educational purposes, designed to show how automatic differentiation works under the hood. It represents computations as a **Directed Acyclic Graph (DAG)** and was inspired by Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd) tutorial. I chose C++ because I am more comfortable with the language and want explicit control over memory, types, and execution.

## Current Status

As of now, the engine includes:

- Core `BBGrade::Node<T>` structure to manage scalars, data storage, and accumulated gradients
- Basic arithmetic & activation ops: addition (`+`), subtraction (`-`), hyperbolic tangent (`tanh`) , ReLU (`relu`), SiLU (`silu`), LReLU (`lrelu`), smht (`smht`)
- Backpropagation (`backPropagation()`) over a DAG
- Basic `Neuron` skeleton structure representing the foundation for neural network layers
- Completed `Layer` and `MLP` (Multi-Layer Perceptron) structures on top of `Neuron`
- Added parameter collection and zeroing gradient utilities

## Roadmap / Next Steps
- Benchmarking and testing a set of neural network

## Build

### Build main code

```bash
./script/build.sh main-exe
```

### Build test code

```bash
./script/build.sh test-exe
```

## Run

### Run main code

```bash
./script/run.sh
```

### Run test code

```bash
./script/test.sh
```

## Draw DAG

```bash
./plot/graph_trace.py
```

## Example

```cpp

    BBGrade::DataSet<double> dataset = 
    {
    BBGrade::X<double>{ 
          BBGrade::Node<double>(2.0), BBGrade::Node<double>(3.0), BBGrade::Node<double>(-1.0)
        },
    BBGrade::X<double>{ 
          BBGrade::Node<double>(3.0), BBGrade::Node<double>(-1.0), BBGrade::Node<double>(0.5)
        },
     BBGrade::X<double>{ 
          BBGrade::Node<double>(0.5), BBGrade::Node<double>(1.0), BBGrade::Node<double>(1.0)
        },
     BBGrade::X<double>{ 
          BBGrade::Node<double>(1.0), BBGrade::Node<double>(1.0), BBGrade::Node<double>(-1.0)
        }
    };

    BBGrade::Y<double> targets = {
        {BBGrade::Node<double>(1.0)}, {BBGrade::Node<double>(-1.0)}, {BBGrade::Node<double>(-1.0)}, {BBGrade::Node<double>(1.0)}
    };

    BBGrade::MLP<double> neural_network(3,{4, 4, 1});

    auto parameters = neural_network.parameters();
    std::println("************************************************");
    std::println("*            Neural Network Info               *");            
    std::println("************************************************");
    std::println("Total Layer           :: {}", neural_network.layers.size());
    std::println("Input  Layer size     :: {}", neural_network.layers.front().neurons.front().weights.size());
    std::println("Total of Hidden Layer :: {}", 2);
    std::println("Hidden Layer size     :: {}", 4);
    std::println("Output Layer size     :: {}", neural_network.layers.back().neurons.size());
    std::println("Total parameters      :: {}", parameters.size());
    std::println("************************************************");

    //I'm using Mean Absolute Error Loss Function on the gradient Descent
    BBGrade::Y<double> ypred = BBGrade::gradientDescent(neural_network, dataset, targets, 500);


    for(std::size_t j = 0; j < dataset.size(); ++j)
    {
        std::println("Target: {} | Prediction: {}", targets[j][0].data(), ypred[j][0].data());
    }

```

### Result

```
************************************************
*            Neural Network Info               *
************************************************
Total Layer           :: 3
Input  Layer size     :: 3
Total of Hidden Layer :: 2
Hidden Layer size     :: 4
Output Layer size     :: 1
Total parameters      :: 41
************************************************
Target: 1  | Prediction:  0.9582104306031036
Target: -1 | Prediction: -0.9199677586112234
Target: -1 | Prediction: -0.9342025834858394
Target: 1  | Prediction:  0.9216810877799856

```


<img src="img/nn.png" alt="Computation DAG" width="2000" height="200">

## Inspiration & Notes

- Inspired by Andrej Karpathy's **micrograd** (Python scalar autograd engine).
- Built strictly as a learning project to understand autograd mechanics rather than a production deep learning library.