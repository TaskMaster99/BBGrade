#include "engine/activation.hpp"
#include "engine/core.hpp"

#include "nn.hpp"

int main()
{
    
    BBGrade::Node<double> x{2.0};
    BBGrade::Node<double> y{-85.0};
    BBGrade::Node<double> z{-3.0};

    auto f = x*y + z;

    BBGrade::smht.operator()<double,1.0,2.0,3.0,4.0>(f);
    
    toJson<double>(f);
}