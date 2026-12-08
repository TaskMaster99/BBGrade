# BBGrade

**BBGrade** is a small autograd engine implemented in C++ for educational purposes, designed to show how automatic differentiation works under the hood. It represents computations as a **Directed Acyclic Graph (DAG)** and was inspired by Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd) tutorial. I chose C++ because I am more comfortable with the language and want explicit control over memory, types, and execution.

## Current Status

As of now, the engine includes:

- Core `BBGrade::NodeValue<double>` structure to manage scalars, data storage, and accumulated gradients
- Basic arithmetic & activation ops: addition (`+`), subtraction (`-`), and hyperbolic tangent (`tanh`)
- Reverse-mode automatic backpropagation (`backward()`) over the DAG
- Basic `Neuron` skeleton structure representing the foundation for neural network layers

## Roadmap / Next Steps

- Complete `Layer` and `MLP` (Multi-Layer Perceptron) structures on top of `Neuron`
- Expand supported operations (multiplication `*`, division `/`, power `pow`, ReLU)
- Add parameter collection and zeroing gradient utilities (`zero_grad()`)
- Write unit tests and simple model training examples (e.g., fitting a binary classification problem or a simple scalar function)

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
BBGrade::NodeValue<double> x{2.0};
BBGrade::NodeValue<double> y{-85.0};
BBGrade::NodeValue<double> z{-3.0};

auto f = x * y + z;
```

This defines the mathematical expression $f(x, y, z) = xy + z$.

Save the computation graph to a JSON file:

```cpp
toJson<double>(f);
```

Then render the DAG representation of the graph:

![Computation DAG](img/nn.png)

## Inspiration & Notes

- Inspired by Andrej Karpathy's **micrograd** (Python scalar autograd engine).
- Built strictly as a learning project to understand autograd mechanics rather than a production deep learning library.