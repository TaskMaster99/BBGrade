#include "engine/activation.hpp"
#include "engine/core.hpp"

#include "nn.hpp"

int main()
{
    BBGrade::Node<double> x{2.0};
    BBGrade::Node<double> w1{3.0};
    BBGrade::Node<double> w2{-0.5};
    BBGrade::Node<double> b1{-1.0};
    BBGrade::Node<double> b2{1.0};


    auto f = BBGrade::sigmoid(BBGrade::relu(x*w1+b1)*w2+b2);
    BBGrade::backPropagation<double>(f);

    toJson<double>(f);
}