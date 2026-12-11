#include "engine/core.hpp"
#include "engine/dag.hpp"
#include "neural_net/core.hpp"

#include <cstddef>
#include <vector>

template<typename  T>
T MSE(std::vector<BBGrade::Node<T>>& real_y, std::vector<std::vector<BBGrade::Node<T>>>& approx_y, std::size_t i)
{
    T res{0};
    for(std::size_t j = 0; j < real_y.size(); ++j)
    {
        auto temp = approx_y[j][i].data() - real_y[i].data();
        res += temp*temp;
    }

    return res/static_cast<T>(real_y.size());
}

int main()
{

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


    BBGrade::Y<double> ypred = BBGrade::gradientDescent(neural_network, dataset, targets, 500);


    for(std::size_t j = 0; j < dataset.size(); ++j)
    {
        std::println("Target: {} | Prediction: {}", targets[j][0].data(), ypred[j][0].data());
    }
}