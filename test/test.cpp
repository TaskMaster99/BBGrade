#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include "engine.hpp"

constexpr double epsilon = 10e-8;

#define COMPARE(a, b)\
{\
    REQUIRE_THAT(a, Catch::Matchers::WithinAbs(b, epsilon));\
}\


TEST_CASE( "Elementary Operations [ * + ]", "[NodeValue]" ) 
{
    BBGrade::NodeValue<double> x{2.0};
    BBGrade::NodeValue<double> y{-8.0};

    auto f = x+y;
    auto g= x*y;

    COMPARE(x.data(), 2.0);
    COMPARE(y.data(), -8.0);

    COMPARE(f.data(), -6);
    COMPARE(g.data(), -16);

    COMPARE(f(0)->data, 2.0);
    COMPARE(f(1)->data, -8.0);

    COMPARE(g(0)->data, 2.0);
    COMPARE(g(1)->data, -8.0);   
}



TEST_CASE( "Operations Combinaison", "[NodeValue]" ) 
{
    BBGrade::NodeValue<double> x{2.0};
    BBGrade::NodeValue<double> y{-8.0};
    BBGrade::NodeValue<double> z{3.0};

    auto f = x + y + z;
    auto g = x * y * z;
    auto h = x * y + z;
    auto j = x + y * z;
    auto i = x*(x + y * z);
    auto k = x * x;

    COMPARE(x.data(), 2.0);
    COMPARE(y.data(), -8.0);
    COMPARE(z.data(), 3.0);

    COMPARE(f.data(), -3);
    COMPARE(g.data(), -48);
    COMPARE(h.data(), -13);
    COMPARE(j.data(), -22);
    COMPARE(i.data(), -44);
    COMPARE(k.data(), 4);

    COMPARE(f(0)->data, -6.0);
    COMPARE(f(1)->data, 3.0);

    COMPARE(g(0)->data, -16.0);
    COMPARE(g(1)->data, 3.0);

    COMPARE(h(0)->data, -16.0);
    COMPARE(h(1)->data, 3.0);

    COMPARE(j(0)->data, 2.0);
    COMPARE(j(1)->data, -24.0);

    COMPARE(i(0)->data, 2.0);
    COMPARE(i(1)->data, -22.0);

    COMPARE(k(0)->data, 2.0);
    COMPARE(k(1)->data, 2.0);
}


TEST_CASE( "Backpropagation", "[NodeValue]" ) 
{
    BBGrade::NodeValue<double> x0{2.0};
    BBGrade::NodeValue<double> y0{-8.0};
    

    BBGrade::NodeValue<double> x1{7.0};
    BBGrade::NodeValue<double> y1{8.0};

    BBGrade::NodeValue<double> x2{7.0};
    BBGrade::NodeValue<double> y2{2.0};
    BBGrade::NodeValue<double> z2{-1.0};
    BBGrade::NodeValue<double> w2{3.0};

    auto f0 = x0 + y0;
    auto f1 = x1 * y1;

    //f(x,y,z, w) = (x + y * w)(x * y * z + w * y)
    auto f2 = (x2 + y2*w2)*(x2*y2*z2 + w2*y2);

    backpropagation<double>(f0);
    backpropagation<double>(f1);
    backpropagation<double>(f2);

    COMPARE(x0.gradient(), 1.0);
    COMPARE(y0.gradient(), 1.0);
    COMPARE(f0.gradient(), 1.0);

    COMPARE(x1.gradient(), 8.0);
    COMPARE(y1.gradient(), 7.0);
    COMPARE(f1.gradient(), 1.0);

    COMPARE(f1.gradient(), 1.0);


    COMPARE(x2.gradient(), -34.0);
    COMPARE(y2.gradient(), -76.0);
    COMPARE(z2.gradient(), 182.0);
    COMPARE(w2.gradient(), 10.0);

    COMPARE(f2.gradient(), 1.0);
}