#pragma  once

#include "neuron.hpp"
#include <cstddef>


namespace BBGrade
{
template<typename  T>
struct Layer
{
    std::vector<Neuron<T>> neurons;
    
    Layer() = default;
    Layer(const std::size_t neuron_input_size, const std::size_t  neuron_size)
    {
        neurons.reserve(neuron_size + 1);

        for(std::size_t i = 0; i < neuron_size; ++i)
        {
            neurons.emplace_back(neuron_input_size);
        }
    }

    std::vector<Node<T>> operator()(const std::vector<Node<T>>& x)
    {
        std::vector<Node<T>> res(neurons.size());
        for(std::size_t i = 0; i < neurons.size(); ++i)
        {
            res[i] = neurons[i](x);
        }
        return res;
    }

    std::vector<Node<T>> parameters()
    {
        std::vector<Node<T>> res;

        for(auto& n : neurons)
        {
            res.append_range(n.parameters());
        }

        return res;
    }
};

}