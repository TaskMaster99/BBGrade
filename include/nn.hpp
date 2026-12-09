#pragma once

#include "engine/core.hpp"
#include <vector>


namespace BBGrade
{
template<typename  T>
struct Neuron
{
    std::vector<std::shared_ptr<Node<T>>> weights;
    std::shared_ptr<Node<T>>              bias;

    void add_weight(std::shared_ptr<Node<T>> weight)
    {
        weights.push_back(std::move(weight));
    }

    void set_bias(std::shared_ptr<Node<T>> b)
    {
        bias = std::move(b);
    }

    Node<T> weightedSum()
    {
        auto res = bias;
        for( std::shared_ptr<Node<T>> w : weights)
        {
            *res = *res + *w; 
        }
        return *res;
    }
};

template<auto activationFunc, typename  T>
Node<T> activate(Neuron<T>& nn)
{
    return activationFunc(nn.weightedSum());
}

}