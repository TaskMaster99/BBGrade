#include "engine.hpp"
#include "nn.hpp"

int main()
{
    
    BBGrade::NodeValue<double> x{2.0};
    BBGrade::NodeValue<double> y{-85.0};
    BBGrade::NodeValue<double> z{-3.0};

    auto f = x*y + z;


    toJson<double>(f);
}