#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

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
    T                                                         data     = T{0};
    T                                                         gradient = T{0};
    OP                                                        op       = NONE;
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
            case OP::TANH       : return "tanh";
            case OP::BIN_STEP   : return "bin_step";
            case OP::ID         : return "identity";
            case OP::SIG        : return "sigmoid";
            case OP::RELU       : return "relu"; 
            case OP::LRELU      : return "lrelu";
            case OP::SILU       : return "silu";
            default:break;
        }

        return "none";
    };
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

    constexpr Node(const Node<T>& v) = default;
    constexpr Node<T>&            operator=(const Node<T>& vnode) = default;

    explicit Node(std::shared_ptr<NodeInfo<T>> p) : ptr(p){};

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