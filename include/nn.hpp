#pragma once

#include "engine.hpp"
#include <vector>


namespace BBGrade
{
template<typename  T>
struct NeuronNode
{
    std::vector<std::shared_ptr<NodeValue<T>>> weights;
    std::shared_ptr<NodeValue<T>>              bias;

    void add_weight(std::shared_ptr<NodeValue<T>> weight)
    {
        weights.push_back(std::move(weight));
    }

    void set_bias(std::shared_ptr<NodeValue<T>> b)
    {
        bias = std::move(b);
    }

    NodeValue<T> weightedSum()
    {
        auto res = bias;
        for( std::shared_ptr<NodeValue<T>> w : weights)
        {
            *res = *res + *w; 
        }
        return *res;
    }
};

template<auto activationFunc, typename  T>
NodeValue<T> activate(NeuronNode<T>& nn)
{
    return activationFunc(nn.weightedSum());
}

}