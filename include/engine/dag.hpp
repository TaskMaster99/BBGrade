#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <cmath>

constexpr double epsilon = 10e-8;

namespace BBGrade
{

enum OP
{
    NONE,
    SUM, 
    SUB,
    MUL, 
    DIV,
    ABS,
    TANH, 
    BIN_STEP,
    ID, 
    SIG,
    SMHT, 
    RELU, 
    LRELU,
    SILU
};

/**
 * @brief NodeInfo struture for the data of a node.
 * @details It's represent the node's info of a DAG. We use this structure to handle node values, id and children.
 * @tparam T type of the values
 */
template<typename T>
struct NodeInfo
{
    public:
    std::uint32_t                                             node_id;
    T                                                         data            = T{0};
    T                                                         gradient        = T{0};
    OP                                                        op              = NONE;
    bool                                                      wasReached      = false;
    std::array<std::shared_ptr<NodeInfo<T>>, 2>               children;
    std::size_t                                               children_count = 0;

    explicit constexpr NodeInfo(std::uint32_t id)             noexcept : node_id(id) {};
    constexpr NodeInfo(std::uint32_t id, const T& d)          noexcept : node_id(id), data(d) {};
    constexpr NodeInfo(std::uint32_t id, const T& d, OP ope)  noexcept : node_id(id), data(d), op(ope){};

    constexpr const char* get_string_op() const
    {
        switch (op) 
        {
            case OP::SUM        : return "+";
            case OP::SUB        : return "-";
            case OP::MUL        : return "*";
            case OP::DIV        : return "/";
            case OP::ABS        : return "tanh";
            case OP::TANH       : return "tanh";
            case OP::BIN_STEP   : return "binst";
            case OP::ID         : return "iden";
            case OP::SIG        : return "sigm";
            case OP::RELU       : return "relu"; 
            case OP::LRELU      : return "lrelu";
            case OP::SILU       : return "silu";
            default:break;
        }

        return "none";
    };

    void backWard()
    {
        auto child1 = children[0];
        auto child2 = children[1];

        if(child1 != nullptr)
        {
            if(child2 != nullptr)
            {
                switch (op) 
                {
                    case OP::SUM : 
                    child1->gradient += gradient;
                    child2->gradient += gradient;
                    break;

                    case OP::SUB : 
                    child1->gradient += gradient;
                    child2->gradient -= gradient;
                    break;

                    case OP::MUL : 
                    child1->gradient += child2->data * gradient;
                    child2->gradient += child1->data * gradient;
                    break;

                    case OP::DIV :
                    child1->gradient += gradient/child2->data;
                    child2->gradient -= (child1->data/(child2->data * child2->data)) * gradient;
                    break;

                    default:
                    break;
                }
            }
            else
            {
                switch(op)
                {
                    case OP::ID : 
                    child1->gradient += gradient;
                    break;

                    case OP::ABS :
                    {
                        auto sign = (child1->data > T{0.0} ? T{1.0} : child1->data < T{0.0} ? T{-1.0} : T{0.0}); 
                        child1->gradient += sign*gradient;
                    }
                    break;

                    case OP::SIG : 
                    child1->gradient += data*(T{1.0} - data)*gradient;
                    break;

                    case OP::TANH : 
                    child1->gradient += (T{1.0} - data*data)*gradient;   
                    break;

                    case OP::RELU : 
                    child1->gradient += (child1->data > T{0.0} ? T{1.0} : T{0.0})*gradient;
                    break;

                    case OP::LRELU : 
                    child1->gradient += (child1->data > T{0.0} ? T{1.0} : T{0.001})*gradient;
                    break;

                    case OP::SILU :
                    {
                        auto d = (T{1.0} + std::exp(-child1->data));
                        d *= d;
                        child1->gradient += ((T{1.0} + std::exp(-child1->data)*(T{1.0} + child1->data))/d)*gradient;
                    }
                    break;

                    default:
                    break;
                }
            }
        }
    }
};

/**
 * @brief Node 
 * @details This structre encapsulate the struct NodeInfo.
 * @tparam T type of the values
 */
template<typename T>
struct Node
{
    public:
    inline static std::uint32_t                   global_node_id = 0UL;
    std::shared_ptr<NodeInfo<T>>                  ptr;

    Node()                                 : ptr(std::make_shared<NodeInfo<T>>(global_node_id++)){};
    explicit Node(const T& d)              : ptr(std::make_shared<NodeInfo<T>>(global_node_id++, d)){};
    Node(const T& d, OP ope) : ptr(std::make_shared<NodeInfo<T>>(global_node_id++, d, ope)) {};

    Node(const Node<T>& v) = default;
    Node<T>&       operator=(const Node<T>& vnode) = default;

    Node(Node<T>&& v) = default;
    Node<T>&  operator=(Node<T>&& vnode) = default;

    Node(std::shared_ptr<NodeInfo<T>> p) : ptr(p){};

    constexpr std::uint32_t                 node_id() const {return ptr->node_id;};

    T&                                            data() {return ptr->data;};
    constexpr const T&                            data() const {return ptr->data;};

    T&                                            gradient(){return ptr->gradient;};
    constexpr const T&                            gradient() const{return ptr->gradient;};

    std::string&                                   op(){return ptr->op;};

    std::array<std::shared_ptr<NodeInfo<T>>, 2>&                   children(){return ptr->children;};

    constexpr std::size_t                                    children_count() const {return ptr->children_count;};
    std::size_t&                                             children_count(){return ptr->children_count;};



    std::shared_ptr<NodeInfo<T>>&       operator()(std::size_t i) {return ptr->children[i];};
    const std::shared_ptr<NodeInfo<T>> operator()(std::size_t i) const {return ptr->children[i];};

    
    friend Node<T>  operator+(const  Node<T>& u, const  Node<T>& v)
    {
        Node<T> res               = {u.data() + v.data(), OP::SUM};
        res(0)                         = u.ptr;
        res(1)                         = v.ptr;
        res.ptr->children_count        = 2; 
        return res;
    }

    friend Node<T>  operator-(const  Node<T>& u, const  Node<T>& v)
    {
        Node<T> res                    = {u.data() - v.data(), OP::SUB};
        res(0)                         = u.ptr;
        res(1)                         = v.ptr;
        res.ptr->children_count        = 2; 
        return res;
    }

    friend Node<T>  operator*(const Node<T>& u, const  Node<T>& v)
    {
        Node<T> res                   = {u.data() * v.data(), OP::MUL};
        res(0)                        = u.ptr;
        res(1)                        = v.ptr;
        res.ptr->children_count       = 2; 
        return res;
    }

    friend Node<T>  operator/(const Node<T>& u, const  Node<T>& v)
    {
        auto safe_denom               = (T{0} <= v.data()) && (v.data() < epsilon) ? v.data() + epsilon : v.data();
        Node<T> res                   = {u.data() / safe_denom, OP::DIV};
        res(0)                        = u.ptr;
        res(1)                        = v.ptr;
        res.ptr->children_count       = 2; 
        return res;
    }

};
}