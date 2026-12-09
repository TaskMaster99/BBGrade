#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include "engine/activation.hpp"
#include "engine/core.hpp"


#define COMPARE(a, b)\
{\
    REQUIRE_THAT(a, Catch::Matchers::WithinAbs(b, epsilon));\
}\


TEST_CASE( "Elementary Operations [ * + ]", "[Node]" ) 
{
    BBGrade::Node<double> x{2.0};
    BBGrade::Node<double> y{-8.0};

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



TEST_CASE( "Operations Combinaison", "[Node]" ) 
{
    BBGrade::Node<double> x{2.0};
    BBGrade::Node<double> y{-8.0};
    BBGrade::Node<double> z{3.0};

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


TEST_CASE( "Backpropagation with elementary operation", "[train]" ) 
{
    BBGrade::Node<double> x0{2.0};
    BBGrade::Node<double> y0{-8.0};
    

    BBGrade::Node<double> x1{7.0};
    BBGrade::Node<double> y1{8.0};

    BBGrade::Node<double> x2{7.0};
    BBGrade::Node<double> y2{2.0};
    BBGrade::Node<double> z2{-1.0};
    BBGrade::Node<double> w2{3.0};

    auto f0 = x0 + y0;
    auto f1 = x1 * y1;

    auto f2 = (x2 + y2*w2)*(x2*y2*z2 + w2*y2);

    BBGrade::backPropagation<double>(f0);
    BBGrade::backPropagation<double>(f1);
    BBGrade::backPropagation<double>(f2);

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

TEST_CASE("Activation Operation", "[train]")
{
    BBGrade::Node<double> a{2.0};
    BBGrade::Node<double> b{-8.0};
    BBGrade::Node<double> c{3.0};
    BBGrade::Node<double> d{1.0};
    BBGrade::Node<double> e{6.0};
    BBGrade::Node<double> f{-73.0};

    auto res0 = BBGrade::identity(a);
    auto res1 = BBGrade::binary_step(b);
    auto res2 = BBGrade::sigmoid(c);
    auto res3 = BBGrade::smht.operator()<double, 2.0, -3.5, -7.0, 8.0>(d);
    auto res4 = BBGrade::relu(d);
    auto res5 = BBGrade::lrelu(e);
    auto res6 = BBGrade::silu(f);

    COMPARE(res0.data(), 2.0);
    COMPARE(res1.data(), 0.0);
    COMPARE(res2.data(), 0.9525741268);
    COMPARE(res3.data(), -20624.9307486559905);
    COMPARE(res4.data(), 1.0);
    COMPARE(res5.data(), 6.0);
    COMPARE(res6.data(), -1.4449*10e-30);   
}

TEST_CASE("BackPropagation on Model 1 : f = sigmoid(relu(x*w1+b1)*w2+b2)", "[train]")
{
    BBGrade::Node<double> x{2.0};
    BBGrade::Node<double> w1{3.0};
    BBGrade::Node<double> w2{-0.5};
    BBGrade::Node<double> b1{-1.0};
    BBGrade::Node<double> b2{1.0};


    auto f = BBGrade::sigmoid(BBGrade::relu(x*w1+b1)*w2+b2);
    BBGrade::backPropagation<double>(f);    
    COMPARE(f.data(), 0.1824255238);
    COMPARE(f.gradient(), 1.0);

    COMPARE(x.gradient(), -0.2237196781);
    COMPARE(w1.gradient(), -0.1491464521);
    COMPARE(w2.gradient(), 0.7457322604);
    COMPARE(b1.gradient(), -0.0745732260);
    COMPARE(b2.gradient(), 0.1491464521);
}


