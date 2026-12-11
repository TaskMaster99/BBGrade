#pragma  once

#include "layer.hpp"
#include <cstddef>


namespace BBGrade
{
template<typename  T>
struct MLP
{
    std::vector<Layer<T>> layers;

    MLP() = delete;
    MLP(const std::size_t  neuron_input_size ,const std::vector<std::size_t>& layer_sizes)
    {
        layers.reserve(layer_sizes.size());

        std::vector<std::size_t> ls;
        ls.reserve(layer_sizes.size() + 1);
        ls.push_back(neuron_input_size);
        ls.append_range(layer_sizes);

        for(std::size_t i = 0; i < layer_sizes.size(); ++i)
        {
            layers.emplace_back(ls[i], ls[i + 1]);
        }

    }

    
    std::vector<Node<T>> operator()(const std::vector<Node<T>>& xin)
    {
        std::vector<Node<T>> xout = xin;
        for(std::size_t i = 0; i < layers.size(); ++i)
        {
            xout = layers[i](xout);
        }
        return xout;
    }

    std::vector<Node<T>> parameters()
    {
        std::vector<Node<T>> res;

        for(auto& l : layers)
        {
            res.append_range(l.parameters());
        }

        return res;
    }

};

}