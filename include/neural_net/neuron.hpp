#pragma once

#include "../engine/core.hpp"
#include "../rng.hpp"
#include "engine/dag.hpp"
#include <cstddef>
#include <vector>


namespace BBGrade
{
template<typename  T>
struct Neuron
{
    std::vector<Node<T>> weights;
    Node<T>              bias;

    static inline PCGEngine gen{PCGEngine{}};

    Neuron() = default;
    Neuron(const std::size_t size)
    {
        weights.reserve(size + 1);

        for(std::size_t i = 0; i < size; ++i)
        {
            weights.emplace_back(randFloat(gen, T{-1.0}, T{1.0}));
        }

        bias = Node<T>(randFloat(gen, T{-1.0}, T{1.0}));
    }

    Node<T> operator=(const Node<T>& n)
    {
        weights = n.weights;
        bias = n.bias;
    }

    Node<T> operator()(const std::vector<Node<T>>& x)
    {
        auto res = bias;
        auto i = 0UL;
        for(auto& w : weights)
        {
            res = res + w * x[i++]; 
        }
        return tanh(res);
    }

    std::vector<Node<T>> parameters()
    {
        auto res = weights;
        res.push_back(bias);
        return res;
    }
};


}