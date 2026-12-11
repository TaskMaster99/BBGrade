#pragma once
#include "mlp.hpp"
#include <cstddef>

namespace BBGrade
{
    template<typename  T>
    inline Node<T> MSE(Y<T>& ypredicted, Y<T>& ytarget, std::size_t M, std::size_t N)
    {
        Node<T> res;
        
        for(std::size_t k = 0; k < M; ++k)
        {
            for(std::size_t j = 0;j < N;++j)
            {
                auto diff   = ypredicted[j][k] - ytarget[j][k];
                res         = res + diff*diff;
            }
        }
        return res / Node<T>(static_cast<T>(M*N));
    }

    template<typename  T>
    inline Node<T> MAE(Y<T>& ypredicted, Y<T>& ytarget, std::size_t M, std::size_t N)
    {
        Node<T> res;
        
        for(std::size_t k = 0; k < M; ++k)
        {
            for(std::size_t j = 0;j < N;++j)
            {
                res = res + abs(ypredicted[j][k] - ytarget[j][k]);
            }
        }
        
        return res / Node<T>(static_cast<T>(M*N));
    }


    template<typename  T>
    Y<T> gradientDescent(
            MLP<T>&                                    neural_network, 
            DataSet<T>                                 dataset, 
            Y<T>                                       targets, 
            std::size_t                                nlearning,
            const T                                    alpha = T{0.01}
    )
    {
        Y<T> ypredicted(dataset.size());

        for(std::size_t n = 0; n < nlearning; ++n)
        {
            std::size_t i = 0;
            for(auto& x : dataset)
            {
                ypredicted[i] = neural_network(x);
                ++i;
            }

            BBGrade::Node<T> loss = MAE(ypredicted, targets,  ypredicted[0].size(),dataset.size());

            BBGrade::backPropagation(loss);
            
            auto parameters = neural_network.parameters();

            for(auto& p : parameters)
                p.data() -= alpha*p.gradient();

            for(auto& p : parameters)
                p.gradient() = T{0.0};
        }
        return ypredicted;
    }
}

