#pragma once

#include "dag.hpp"
#include <cmath>

namespace BBGrade
{

constexpr auto identity = []<typename  T>(const Node<T>& v) -> Node<T>
{
    Node<T> res                     = {v.data(), OP::ID};
    res(0)                          = v.ptr;
    res.ptr->children_count         = 1;
    return res;
};

constexpr auto abs = []<typename  T>(const Node<T>& v) -> Node<T>
{
    Node<T> res                     = {std::abs(v.data()), OP::ABS};
    res(0)                          = v.ptr;
    res.ptr->children_count         = 1;
    return res;
};

constexpr auto binary_step = []<typename  T>(const Node<T>& v) -> Node<T>
{
    Node<T> res                     = {v.data() < T{0.0} ? T{0.0} : T{1.0}, OP::BIN_STEP};
    res(0)                          = v.ptr;
    res.ptr->children_count         = 1;
    return res;
};

constexpr auto sigmoid = []<typename  T>(const Node<T>& v) -> Node<T>
{
    Node<T> res                     = {T{1.0}/(T{1.0} + std::exp(-v.data())), OP::SIG};
    res(0)                          = v.ptr;
    res.ptr->children_count         = 1;
    return res;
};

constexpr auto tanh = []<typename  T>(const Node<T>& v) -> Node<T>
{
    Node<T> res                     = {std::tanh(v.data()), OP::TANH};
    res(0)                          = v.ptr;
    res.ptr->children_count         = 1;
    return res;
};

constexpr auto smht = []<typename T, T a, T b, T c, T d>(const Node<T>& v) -> Node<T>
{
    auto num                        = (std::exp(a*v.data()) - std::exp(-b*v.data()));
    auto denum                      = (std::exp(c*v.data()) + std::exp(-d*v.data()));

    auto safe_denum                 = (T{0.0} <= denum) && (denum < T{epsilon}) ? denum + epsilon : denum;
    Node<T> res                     = {num/safe_denum, OP::SMHT};
    res(0)                          = v.ptr;
    res.ptr->children_count         = 1;
    return res;
};

constexpr auto relu = []<typename T>(const Node<T>& v) -> Node<T>
{
    Node<T> res                     = {v.data() <= T{0} ? T{0} : v.data(), OP::RELU};
    res(0)                          = v.ptr;
    res.ptr->children_count         = 1;
    return res;
};

constexpr auto lrelu = []<typename T>(const Node<T>& v) -> Node<T>
{
    Node<T> res                     = {v.data() <= T{0} ? 0.01*v.data() : v.data(), OP::LRELU};
    res(0)                          = v.ptr;
    res.ptr->children_count         = 1;
    return res;
};

constexpr auto silu = []<typename T>(const Node<T>& v) -> Node<T>
{
    auto num               = v.data();
    auto denum                      = T{1.0} + std::exp(-v.data());

    Node<T> res                     = {num/denum, OP::SILU};
    res(0)                          = v.ptr;
    res.ptr->children_count         = 1;
    return res;
};

}